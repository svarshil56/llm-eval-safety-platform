# Database Indexing

## Why Database Indexes Are Useful

Database indexes are auxiliary data structures—most commonly B-tree or hash indexes—that allow a database engine to locate matching rows quickly without scanning every row in a table. By reducing full table scans to logarithmic or constant-time lookups, indexes dramatically improve read query latency on large datasets.

Indexes are especially effective for columns used frequently in `WHERE` filters, `JOIN` conditions, `ORDER BY` clauses, and uniqueness constraints.

## Trade-offs and Index Design

Every index consumes additional disk space and memory, and adds write overhead because `INSERT`, `UPDATE`, and `DELETE` statements must keep the index synchronized with the table data.

Effective index design prioritizes high-selectivity columns and composite index column ordering that matches the query's most selective filter predicates first.
