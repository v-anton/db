---
'@tanstack/db': patch
---

Extend direct `Collection` `BTreeIndex` probing (`backingA`) in `processJoins` to filtered and ordered eager left sources by passing single-source pushed-down left `WHERE` predicates as a pre-enrichment `rowFilter` and skipping `backingA` only when `processOrderBy` activates ordered source loading for that source.
