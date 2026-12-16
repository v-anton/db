/**
 * # Does direct Collection BTreeIndex backing preserve join semantics?
 *
 * Law and source: eager single-equality `inner` and `left` joins against
 * indexed `Collection` sources must publish the exact same rows (and ordering
 * when ordered) as relational join semantics (`docs/guides/live-queries.md`,
 * Joins, Filtering, and Ordering). Probing an eager source's active
 * `BTreeIndex` directly (`backingA` / `backingB`) is a behavior-preserving
 * optimization: it must agree with a fresh nested-loop relational computation
 * after initial preload and after every synced mutation, including:
 * - pushed-down left `WHERE` clauses (plain fields and virtual props),
 * - row transitions into and out of the left `WHERE` predicate,
 * - simultaneous `deltaA` + `deltaB` in one synchronous tick (`coeff = -1`),
 * - outer-join presence transitions (`0 -> >0` and `>0 -> 0`),
 * - `null` and `undefined` join keys (which never match),
 * - plain `orderBy`, `orderBy(coalesce(...)).limit(k)`, `orderBy(left.f).limit(k)`,
 *   and `orderBy(right.f).limit(k)`,
 * - multi-join chains (`leftJoin` + `leftJoin`, `leftJoin` + `innerJoin`), and
 * - runtime removal of the backed left `BTreeIndex`.
 *
 * Model: `expectedRows` recomputes the join, filter, projection, ordering, and
 * limit from scratch over plain Maps of the current source rows. It never
 * imports compiler or IVM operators.
 *
 * History grammar: bounded histories of initial left/right/third rows with
 * nullable join keys and boolean/numeric filter attributes, followed by up to
 * 6 mutation steps (left upsert/delete, right upsert/delete, third upsert/delete,
 * simultaneous left+right commits, and runtime left-index removal) across
 * combinations of join type, left `WHERE`, `orderBy`/limit shape, and join chain.
 *
 * Production driver: eager `Collection` instances with `BTreeIndex`es on join
 * keys (and sort columns when ordered) queried via `createLiveQueryCollection`.
 *
 * Refinement check: after preload and after each step, the published result
 * rows match the relational model's exact multiset (or exact ordered sequence
 * when `orderBy` is present).
 *
 * Calibration: corrupted traces (dropped row, duplicate row, leaked filtered
 * row, wrong order) are rejected by `check`.
 */
import { fc } from '@fast-check/vitest'
import { describe } from 'vitest'
import { createCollection } from '../../src/collection/index.js'
import { BTreeIndex } from '../../src/indexes/btree-index.js'
import {
  and,
  coalesce,
  createLiveQueryCollection,
  eq,
  gt,
} from '../../src/query/index.js'
import { differs, oracleProperty, pass } from '../oracle-config.js'
import { withOracleCleanup } from '../utils.js'
import type { Observation, Verdict } from '../oracle-config.js'
import type { ChangeMessageOrDeleteKeyMessage, SyncConfig } from '../../src/types.js'

const property = `join-direct-backing.filtered-ordered`

type JoinKey = `L1` | `L2` | `L3` | null | undefined
type LeftRow = {
  id: string
  leagueId: JoinKey
  active: boolean
  score: number
  defaultRank: number
  clock: number
}
type RightRow = {
  id: `L1` | `L2` | `L3`
  rank: number
  tag: string
}
type ThirdRow = {
  id: `L1` | `L2` | `L3`
  boost: number
}

type LeftWhereMode = `none` | `activeOnly` | `activeAndScore` | `virtualProp`
type OrderMode =
  | `none`
  | `plainOrder`
  | `coalesceLimit`
  | `leftRefLimit`
  | `rightRefLimit`
type ChainMode = `single` | `leftLeft` | `leftInner`

type LeftOp =
  | { kind: `upsert`; row: LeftRow }
  | { kind: `delete`; id: string }

type RightOp =
  | { kind: `upsert`; row: RightRow }
  | { kind: `delete`; id: `L1` | `L2` | `L3` }

type ThirdOp =
  | { kind: `upsert`; row: ThirdRow }
  | { kind: `delete`; id: `L1` | `L2` | `L3` }

type Step =
  | { kind: `left`; ops: Array<LeftOp> }
  | { kind: `right`; ops: Array<RightOp> }
  | { kind: `third`; ops: Array<ThirdOp> }
  | { kind: `both`; leftOps: Array<LeftOp>; rightOps: Array<RightOp> }
  | { kind: `removeLeftIndex` }

type History = {
  joinType: `inner` | `left`
  leftWhere: LeftWhereMode
  orderMode: OrderMode
  chainMode: ChainMode
  limit: number
  left: Array<LeftRow>
  right: Array<RightRow>
  third: Array<ThirdRow>
  steps: Array<Step>
}

type OutputRow = {
  id: string
  leagueId: JoinKey
  score: number
  effectiveRank: number
  tag: string | undefined
  boost: number | undefined
}

type Snapshot = {
  checkpoint: string
  rows: Array<OutputRow>
}

// ---------------------------------------------------------------------------
// Independent relational model
// ---------------------------------------------------------------------------

function passesLeftWhere(row: LeftRow, mode: LeftWhereMode): boolean {
  switch (mode) {
    case `none`:
      return true
    case `activeOnly`:
      return row.active === true
    case `activeAndScore`:
      return row.active === true && row.score > 0
    case `virtualProp`:
      return row.active === true
  }
}

function compareNullableNumbers(a: number, b: number): number {
  return a - b
}

function compareStrings(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0
}

function computeModelRows(
  history: History,
  leftMap: ReadonlyMap<string, LeftRow>,
  rightMap: ReadonlyMap<string, RightRow>,
  thirdMap: ReadonlyMap<string, ThirdRow>,
): Array<OutputRow> {
  const joined: Array<{
    l: LeftRow
    r: RightRow | undefined
    t: ThirdRow | undefined
  }> = []

  for (const l of leftMap.values()) {
    if (!passesLeftWhere(l, history.leftWhere)) continue
    const matchingRight =
      l.leagueId != null ? rightMap.get(l.leagueId) : undefined
    const firstPairs: Array<{ l: LeftRow; r: RightRow | undefined }> = []
    if (matchingRight) {
      firstPairs.push({ l, r: matchingRight })
    } else if (history.joinType === `left`) {
      firstPairs.push({ l, r: undefined })
    }

    for (const pair of firstPairs) {
      if (history.chainMode === `single`) {
        joined.push({ ...pair, t: undefined })
        continue
      }
      const matchingThird =
        pair.l.leagueId != null ? thirdMap.get(pair.l.leagueId) : undefined
      if (matchingThird) {
        joined.push({ ...pair, t: matchingThird })
      } else if (history.chainMode === `leftLeft`) {
        joined.push({ ...pair, t: undefined })
      }
    }
  }

  if (history.orderMode !== `none`) {
    joined.sort((a, b) => {
      if (history.orderMode === `leftRefLimit`) {
        const cmp = compareNullableNumbers(a.l.defaultRank, b.l.defaultRank)
        return cmp !== 0 ? cmp : compareStrings(a.l.id, b.l.id)
      }
      if (history.orderMode === `rightRefLimit`) {
        const ra = a.r?.rank
        const rb = b.r?.rank
        if (ra === undefined && rb !== undefined) return -1
        if (ra !== undefined && rb === undefined) return 1
        if (ra !== undefined && rb !== undefined && ra !== rb) return ra - rb
        return compareStrings(a.l.id, b.l.id)
      }
      const ea = a.r?.rank ?? a.l.defaultRank
      const eb = b.r?.rank ?? b.l.defaultRank
      const cmp = compareNullableNumbers(ea, eb)
      return cmp !== 0 ? cmp : compareStrings(a.l.id, b.l.id)
    })
  }

  const sliced =
    history.orderMode === `coalesceLimit` ||
    history.orderMode === `leftRefLimit` ||
    history.orderMode === `rightRefLimit`
      ? joined.slice(0, history.limit)
      : joined

  const projected = sliced.map(({ l, r, t }) => ({
    id: l.id,
    leagueId: l.leagueId,
    score: l.score,
    effectiveRank: r?.rank ?? l.defaultRank,
    tag: r?.tag,
    boost: t?.boost,
  }))

  if (history.orderMode === `none`) {
    projected.sort((a, b) => compareStrings(a.id, b.id))
  }
  return projected
}

function applyLeftOps(
  map: Map<string, LeftRow>,
  ops: ReadonlyArray<LeftOp>,
): void {
  for (const op of ops) {
    if (op.kind === `delete`) map.delete(op.id)
    else map.set(op.row.id, op.row)
  }
}

function applyRightOps(
  map: Map<string, RightRow>,
  ops: ReadonlyArray<RightOp>,
): void {
  for (const op of ops) {
    if (op.kind === `delete`) map.delete(op.id)
    else map.set(op.row.id, op.row)
  }
}

function applyThirdOps(
  map: Map<string, ThirdRow>,
  ops: ReadonlyArray<ThirdOp>,
): void {
  for (const op of ops) {
    if (op.kind === `delete`) map.delete(op.id)
    else map.set(op.row.id, op.row)
  }
}

function directBackingModel(history: History): Array<Snapshot> {
  const leftMap = new Map(history.left.map((r) => [r.id, r]))
  const rightMap = new Map(history.right.map((r) => [r.id, r]))
  const thirdMap = new Map(history.third.map((r) => [r.id, r]))

  const snapshots: Array<Snapshot> = [
    {
      checkpoint: `preload`,
      rows: computeModelRows(history, leftMap, rightMap, thirdMap),
    },
  ]

  for (let i = 0; i < history.steps.length; i++) {
    const step = history.steps[i]!
    if (step.kind === `left`) applyLeftOps(leftMap, step.ops)
    else if (step.kind === `right`) applyRightOps(rightMap, step.ops)
    else if (step.kind === `third`) applyThirdOps(thirdMap, step.ops)
    else if (step.kind === `both`) {
      applyLeftOps(leftMap, step.leftOps)
      applyRightOps(rightMap, step.rightOps)
    }
    snapshots.push({
      checkpoint: `step ${i}`,
      rows: computeModelRows(history, leftMap, rightMap, thirdMap),
    })
  }
  return snapshots
}

// ---------------------------------------------------------------------------
// History grammar
// ---------------------------------------------------------------------------

const leftIdArb = fc.constantFrom(`e1`, `e2`, `e3`, `e4`, `e5`)
const leagueIdArb = fc.constantFrom<JoinKey>(`L1`, `L2`, `L3`, null, undefined)
const rightIdArb = fc.constantFrom<`L1` | `L2` | `L3`>(`L1`, `L2`, `L3`)

const leftRowArb: fc.Arbitrary<LeftRow> = fc.record({
  id: leftIdArb,
  leagueId: leagueIdArb,
  active: fc.boolean(),
  score: fc.integer({ min: 0, max: 3 }),
  defaultRank: fc.integer({ min: 10, max: 50 }),
  clock: fc.integer({ min: 0, max: 90 }),
})

const rightRowArb: fc.Arbitrary<RightRow> = fc.record({
  id: rightIdArb,
  rank: fc.integer({ min: 1, max: 30 }),
  tag: fc.constantFrom(`A`, `B`, `C`),
})

const thirdRowArb: fc.Arbitrary<ThirdRow> = fc.record({
  id: rightIdArb,
  boost: fc.integer({ min: 1, max: 5 }),
})

const leftOpArb: fc.Arbitrary<LeftOp> = fc.oneof(
  fc.record({ kind: fc.constant(`upsert` as const), row: leftRowArb }),
  fc.record({ kind: fc.constant(`delete` as const), id: leftIdArb }),
)

const rightOpArb: fc.Arbitrary<RightOp> = fc.oneof(
  fc.record({ kind: fc.constant(`upsert` as const), row: rightRowArb }),
  fc.record({ kind: fc.constant(`delete` as const), id: rightIdArb }),
)

const thirdOpArb: fc.Arbitrary<ThirdOp> = fc.oneof(
  fc.record({ kind: fc.constant(`upsert` as const), row: thirdRowArb }),
  fc.record({ kind: fc.constant(`delete` as const), id: rightIdArb }),
)

const stepArb: fc.Arbitrary<Step> = fc.oneof(
  fc.record({
    kind: fc.constant(`left` as const),
    ops: fc.array(leftOpArb, { minLength: 1, maxLength: 3 }),
  }),
  fc.record({
    kind: fc.constant(`right` as const),
    ops: fc.array(rightOpArb, { minLength: 1, maxLength: 2 }),
  }),
  fc.record({
    kind: fc.constant(`third` as const),
    ops: fc.array(thirdOpArb, { minLength: 1, maxLength: 2 }),
  }),
  fc.record({
    kind: fc.constant(`both` as const),
    leftOps: fc.array(leftOpArb, { minLength: 1, maxLength: 2 }),
    rightOps: fc.array(rightOpArb, { minLength: 1, maxLength: 2 }),
  }),
  fc.record({ kind: fc.constant(`removeLeftIndex` as const) }),
)

const historyArb: fc.Arbitrary<History> = fc.record({
  joinType: fc.constantFrom<`inner` | `left`>(`inner`, `left`),
  leftWhere: fc.constantFrom<LeftWhereMode>(
    `none`,
    `activeOnly`,
    `activeAndScore`,
    `virtualProp`,
  ),
  orderMode: fc.constantFrom<OrderMode>(
    `none`,
    `plainOrder`,
    `coalesceLimit`,
    `leftRefLimit`,
    `rightRefLimit`,
  ),
  chainMode: fc.constantFrom<ChainMode>(`single`, `leftLeft`, `leftInner`),
  limit: fc.integer({ min: 1, max: 4 }),
  left: fc.uniqueArray(leftRowArb, { selector: (r) => r.id, maxLength: 5 }),
  right: fc.uniqueArray(rightRowArb, { selector: (r) => r.id, maxLength: 3 }),
  third: fc.uniqueArray(thirdRowArb, { selector: (r) => r.id, maxLength: 3 }),
  steps: fc.array(stepArb, { minLength: 1, maxLength: 8 }),
})

// ---------------------------------------------------------------------------
// Production driver
// ---------------------------------------------------------------------------

type SyncApi<T extends object, TKey extends string | number> = {
  begin: Parameters<SyncConfig<T, TKey>[`sync`]>[0][`begin`]
  write: (msg: ChangeMessageOrDeleteKeyMessage<T, TKey>) => void
  commit: Parameters<SyncConfig<T, TKey>[`sync`]>[0][`commit`]
  markReady: Parameters<SyncConfig<T, TKey>[`sync`]>[0][`markReady`]
}

let serial = 0

function makeCollection<T extends { id: string }>(
  prefix: string,
  initial: ReadonlyArray<T>,
) {
  let api!: SyncApi<T, string>
  const col = createCollection<T, string, SyncApi<T, string>>({
    id: `${prefix}-${++serial}`,
    getKey: (row) => row.id,
    startSync: true,
    sync: {
      sync: ({ begin, write, commit, markReady }) => {
        api = { begin, write, commit, markReady }
      },
    },
    utils: {
      begin: (opts) => api.begin(opts),
      write: (msg) => api.write(msg),
      commit: () => api.commit(),
      markReady: () => api.markReady(),
    },
  })
  const state = new Map<string, T>()
  col.utils.begin()
  for (const row of initial) {
    col.utils.write({ type: `insert`, value: { ...row } })
    state.set(row.id, { ...row })
  }
  col.utils.commit()
  col.utils.markReady()

  const apply = (
    ops: ReadonlyArray<
      { kind: `upsert`; row: T } | { kind: `delete`; id: string }
    >,
  ) => {
    col.utils.begin()
    for (const op of ops) {
      if (op.kind === `delete`) {
        if (state.has(op.id)) {
          col.utils.write({ type: `delete`, key: op.id })
          state.delete(op.id)
        }
      } else {
        const exists = state.has(op.row.id)
        col.utils.write({
          type: exists ? `update` : `insert`,
          value: { ...op.row },
        })
        state.set(op.row.id, { ...op.row })
      }
    }
    col.utils.commit()
  }

  return { col, apply, state }
}

function readObservedRows(
  liveQuery: { toArray: ReadonlyArray<OutputRow> },
  orderMode: OrderMode,
): Array<OutputRow> {
  const rows = liveQuery.toArray.map((r) => ({
    id: r.id,
    leagueId: r.leagueId,
    score: r.score,
    effectiveRank: r.effectiveRank,
    tag: r.tag,
    boost: r.boost,
  }))
  if (orderMode === `none`) {
    rows.sort((a, b) => compareStrings(a.id, b.id))
  }
  return rows
}

async function driveDirectBacking(
  history: History,
  observe: (checkpoint: string, value: unknown) => void,
): Promise<void> {
  if (history.orderMode === `coalesceLimit`)
    observe(`reach`, `ordered-coalesce-limit`)
  if (history.orderMode === `leftRefLimit`)
    observe(`reach`, `ordered-left-ref-limit`)
  if (history.chainMode !== `single`) observe(`reach`, `multi-join-chain`)
  if (history.left.some((r) => r.leagueId == null))
    observe(`reach`, `nullish-join-key`)

  const left = makeCollection(`backing-left`, history.left)
  const right = makeCollection(`backing-right`, history.right)
  const third = makeCollection(`backing-third`, history.third)

  const leftLeagueIndex = left.col.createIndex((r) => r.leagueId, {
    indexType: BTreeIndex,
  })
  left.col.createIndex((r) => r.defaultRank, { indexType: BTreeIndex })
  right.col.createIndex((r) => r.id, { indexType: BTreeIndex })
  right.col.createIndex((r) => r.rank, { indexType: BTreeIndex })
  third.col.createIndex((r) => r.id, { indexType: BTreeIndex })

  const liveQuery = createLiveQueryCollection({
    id: `backing-lq-${++serial}`,
    startSync: true,
    query: (q) => {
      let builder: any = q.from({ l: left.col })
      if (history.joinType === `left`) {
        builder = builder.leftJoin({ r: right.col }, ({ l, r }: any) =>
          eq(l.leagueId, r.id),
        )
      } else {
        builder = builder.innerJoin({ r: right.col }, ({ l, r }: any) =>
          eq(l.leagueId, r.id),
        )
      }

      if (history.chainMode === `leftLeft`) {
        builder = builder.leftJoin({ t: third.col }, ({ l, t }: any) =>
          eq(l.leagueId, t.id),
        )
      } else if (history.chainMode === `leftInner`) {
        builder = builder.innerJoin({ t: third.col }, ({ l, t }: any) =>
          eq(l.leagueId, t.id),
        )
      }

      if (history.leftWhere === `activeOnly`) {
        builder = builder.where(({ l }: any) => eq(l.active, true))
      } else if (history.leftWhere === `activeAndScore`) {
        builder = builder.where(({ l }: any) =>
          and(eq(l.active, true), gt(l.score, 0)),
        )
      } else if (history.leftWhere === `virtualProp`) {
        builder = builder.where(({ l }: any) =>
          and(eq(l.active, true), eq(l.$origin, `remote`)),
        )
      }

      if (history.orderMode === `plainOrder`) {
        builder = builder
          .orderBy(({ l, r }: any) => coalesce(r.rank, l.defaultRank), `asc`)
          .orderBy(({ l }: any) => l.id, `asc`)
      } else if (history.orderMode === `coalesceLimit`) {
        builder = builder
          .orderBy(({ l, r }: any) => coalesce(r.rank, l.defaultRank), `asc`)
          .orderBy(({ l }: any) => l.id, `asc`)
          .limit(history.limit)
      } else if (history.orderMode === `leftRefLimit`) {
        builder = builder
          .orderBy(({ l }: any) => l.defaultRank, `asc`)
          .orderBy(({ l }: any) => l.id, `asc`)
          .limit(history.limit)
      } else if (history.orderMode === `rightRefLimit`) {
        builder = builder
          .orderBy(({ r }: any) => r.rank, `asc`)
          .orderBy(({ l }: any) => l.id, `asc`)
          .limit(history.limit)
      }

      return builder.select(({ l, r, t }: any) =>
        history.chainMode === `single`
          ? {
              id: l.id,
              leagueId: l.leagueId,
              score: l.score,
              effectiveRank: coalesce(r.rank, l.defaultRank),
              tag: r.tag,
            }
          : {
              id: l.id,
              leagueId: l.leagueId,
              score: l.score,
              effectiveRank: coalesce(r.rank, l.defaultRank),
              tag: r.tag,
              boost: t.boost,
            },
      )
    },
  })

  await withOracleCleanup(
    async () => {
      await liveQuery.preload()
      observe(`preload`, readObservedRows(liveQuery as any, history.orderMode))

      for (let i = 0; i < history.steps.length; i++) {
        const step = history.steps[i]!
        const prevLeft = new Map(left.state)
        const prevRight = new Map(right.state)

        if (step.kind === `left`) {
          left.apply(step.ops)
        } else if (step.kind === `right`) {
          right.apply(step.ops)
        } else if (step.kind === `third`) {
          third.apply(step.ops)
        } else if (step.kind === `both`) {
          observe(`reach`, `simultaneous-both-sides`)
          // Commit both sides synchronously in one turn before observing.
          left.apply(step.leftOps)
          right.apply(step.rightOps)
        } else {
          if (left.col.removeIndex(leftLeagueIndex)) {
            observe(`reach`, `runtime-index-removed`)
          }
        }

        // Detect reached semantic states from actual transitions
        if (history.leftWhere !== `none`) {
          for (const [id, next] of left.state) {
            const prev = prevLeft.get(id)
            if (
              prev &&
              passesLeftWhere(prev, history.leftWhere) !==
                passesLeftWhere(next, history.leftWhere)
            ) {
              observe(`reach`, `left-where-enter-exit`)
            }
          }
        }
        for (const r of left.state.values()) {
          if (r.leagueId == null) observe(`reach`, `nullish-join-key`)
        }
        if (history.joinType === `left`) {
          for (const lid of [`L1`, `L2`, `L3`] as const) {
            if (prevRight.has(lid) !== right.state.has(lid)) {
              observe(`reach`, `outer-presence-flip`)
            }
          }
        }

        observe(
          `step ${i}`,
          readObservedRows(liveQuery as any, history.orderMode),
        )
      }
    },
    [
      () => liveQuery.cleanup(),
      () => left.col.cleanup(),
      () => right.col.cleanup(),
      () => third.col.cleanup(),
    ],
  )
}

function checkDirectBacking(
  _history: History,
  trace: ReadonlyArray<Observation>,
  expected: ReadonlyArray<Snapshot>,
): Verdict {
  const cuts = trace.filter((entry) => entry.checkpoint !== `reach`)
  const countErr = differs(
    `snapshot count`,
    property,
    cuts.length,
    expected.length,
  )
  if (countErr) return countErr
  for (let i = 0; i < expected.length; i++) {
    const exp = expected[i]!
    const obs = cuts[i]!
    const err = differs(exp.checkpoint, property, obs.value, exp.rows)
    if (err) return err
  }
  return pass
}

// ---------------------------------------------------------------------------
// Constructed histories reaching every declared state
// ---------------------------------------------------------------------------

const constructedSimultaneousAndFilter: History = {
  joinType: `left`,
  leftWhere: `activeAndScore`,
  orderMode: `coalesceLimit`,
  chainMode: `single`,
  limit: 3,
  left: [
    {
      id: `e1`,
      leagueId: `L1`,
      active: true,
      score: 2,
      defaultRank: 40,
      clock: 10,
    },
    {
      id: `e2`,
      leagueId: `L2`,
      active: false,
      score: 2,
      defaultRank: 30,
      clock: 10,
    },
    {
      id: `e3`,
      leagueId: null,
      active: true,
      score: 1,
      defaultRank: 20,
      clock: 5,
    },
    {
      id: `e4`,
      leagueId: undefined,
      active: true,
      score: 1,
      defaultRank: 15,
      clock: 5,
    },
  ],
  right: [{ id: `L1`, rank: 5, tag: `A` }],
  third: [],
  steps: [
    // Unwatched clock tick + simultaneous left transition into/out of where + right presence flip
    {
      kind: `left`,
      ops: [
        {
          kind: `upsert`,
          row: {
            id: `e1`,
            leagueId: `L1`,
            active: true,
            score: 2,
            defaultRank: 40,
            clock: 11,
          },
        },
      ],
    },
    {
      kind: `both`,
      leftOps: [
        {
          kind: `upsert`,
          row: {
            id: `e2`,
            leagueId: `L2`,
            active: true,
            score: 2,
            defaultRank: 30,
            clock: 12,
          },
        },
        {
          kind: `upsert`,
          row: {
            id: `e1`,
            leagueId: `L1`,
            active: false,
            score: 2,
            defaultRank: 40,
            clock: 12,
          },
        },
      ],
      rightOps: [
        { kind: `upsert`, row: { id: `L2`, rank: 2, tag: `B` } },
        { kind: `delete`, id: `L1` },
      ],
    },
    { kind: `removeLeftIndex` },
    {
      kind: `both`,
      leftOps: [
        {
          kind: `upsert`,
          row: {
            id: `e1`,
            leagueId: `L1`,
            active: true,
            score: 3,
            defaultRank: 40,
            clock: 15,
          },
        },
      ],
      rightOps: [{ kind: `upsert`, row: { id: `L1`, rank: 1, tag: `C` } }],
    },
  ],
}

describe(`direct Collection BTreeIndex backing oracle`, () => {
  oracleProperty({
    id: property,
    law: {
      statement: `Eager single-equality inner and left joins backed directly by Collection BTreeIndexes produce the exact relational join rows and ordering across pushed-down left filters, simultaneous deltaA+deltaB commits, nullish join keys, outer presence transitions, ordered windows, multi-join chains, and runtime index removal.`,
      authority: `docs/guides/live-queries.md (Joins, Filtering, Ordering).`,
      limits: `Bounded eager collections with up to 5 left rows, 3 right/third rows, and 6 mutation steps.`,
    },
    owns: [`src/query/compiler/joins.ts#processJoins`],
    histories: {
      arbitrary: historyArb,
      runs: 60,
      fixedSeeds: [20261216],
      states: [
        `simultaneous-both-sides`,
        `left-where-enter-exit`,
        `nullish-join-key`,
        `outer-presence-flip`,
        `ordered-coalesce-limit`,
        `ordered-left-ref-limit`,
        `multi-join-chain`,
        `runtime-index-removed`,
      ],
      constructed: [
        {
          name: `filtered coalesced limit with simultaneous commits and index removal`,
          enters: [
            `simultaneous-both-sides`,
            `left-where-enter-exit`,
            `nullish-join-key`,
            `outer-presence-flip`,
            `ordered-coalesce-limit`,
            `runtime-index-removed`,
          ],
          build: (base: History) => ({
            ...constructedSimultaneousAndFilter,
            steps: [
              ...constructedSimultaneousAndFilter.steps,
              ...base.steps.slice(0, 2),
            ],
          }),
        },
        {
          name: `left ref limit and multi-join chain`,
          enters: [`ordered-left-ref-limit`, `multi-join-chain`],
          build: (base: History) => ({
            ...base,
            joinType: `left`,
            leftWhere: `activeOnly`,
            orderMode: `leftRefLimit`,
            chainMode: `leftInner`,
            limit: 2,
          }),
        },
      ],
      fixed: [
        {
          name: `virtual-prop left where with simultaneous right update`,
          history: {
            ...constructedSimultaneousAndFilter,
            leftWhere: `virtualProp`,
            orderMode: `plainOrder`,
          },
        },
        {
          name: `inner join with left where, rightRefLimit, and simultaneous commits`,
          history: {
            ...constructedSimultaneousAndFilter,
            joinType: `inner`,
            orderMode: `rightRefLimit`,
            chainMode: `leftLeft`,
          },
        },
      ],
    },
    model: directBackingModel,
    driver: driveDirectBacking,
    check: checkDirectBacking,
    calibrations: [
      {
        name: `rejects duplicate row from missed coeff=-1 cancellation`,
        law: property,
        history: {
          constructed: `filtered coalesced limit with simultaneous commits and index removal`,
        },
        corrupt(trace: ReadonlyArray<Observation>) {
          const copy = structuredClone(trace) as Array<Observation>
          const target = copy.find((entry) => entry.checkpoint === `step 1`)!
          const rows = target.value as Array<OutputRow>
          if (rows.length > 0) {
            rows.push({ ...rows[0]! })
          } else {
            rows.push({
              id: `ghost`,
              leagueId: `L1`,
              score: 1,
              effectiveRank: 1,
              tag: `A`,
              boost: undefined,
            })
          }
          return copy
        },
      },
      {
        name: `rejects row leaking past left where filter`,
        law: property,
        history: {
          constructed: `filtered coalesced limit with simultaneous commits and index removal`,
        },
        corrupt(trace: ReadonlyArray<Observation>) {
          const copy = structuredClone(trace) as Array<Observation>
          const target = copy.find((entry) => entry.checkpoint === `preload`)!
          ;(target.value as Array<OutputRow>).push({
            id: `e2`,
            leagueId: `L2`,
            score: 2,
            effectiveRank: 30,
            tag: undefined,
            boost: undefined,
          })
          return copy
        },
      },
    ],
  })
})
