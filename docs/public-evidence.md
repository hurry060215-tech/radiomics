# Public historical evidence and redaction

Historical measurements are preserved. The public tree contains both separately
named derivatives and in-place path-redacted views of active file names. The
first set retains the archive revision in the manifest header. A second set
contains 15 additional files from commit `3676780`, including a plain pip log and
a compressed JSON Lines stream. Each of those records supplies its own
`source_revision`. The original bytes were retained outside the Git worktree.

The [public evidence manifest](public-evidence-manifest.json) records each
original repository-relative filename, original SHA256 and byte count, and its
public derivative's filename, SHA256 and byte count. The external archive's
`MANIFEST.json` also records the source paths and archival timestamps.
Archived originals preserve the checked-out working-tree bytes without newline
rewriting. A separate `source_git_blob_sha256` identifies Git-normalized bytes
when Windows checkout line endings differ from the stored Git blob.

## What changed in public derivatives

Only machine-local path prefixes and environment directory labels were replaced.
The rule covers absolute Windows, UNC and Unix filesystem paths, rather than
allowing paths outside any one platform directory. URLs and relative paths stay intact.
`$WORKDIR` denotes the original working directory; `reference-env` denotes an
external reference environment. These are provenance placeholders, not commands
that were executed during the historical experiment.

Feature values, timings, memory values, numerical types, observation counts and
observation order were retained. Object keys that were themselves absolute file
paths were redacted with the same rule. The derivative JSON serialization and
the compressed derivative's bytes therefore have their own SHA256 identities.
No experiment, Golden reference or benchmark observation was rerun or rerecorded
to create these public views.

Run `python tools/redact_public_evidence.py --check` to check all tracked source
files for local paths, including escaped strings in JSON, notebooks and
gzip-compressed text. Every declared derivative also has a byte count and a
SHA-256 digest. The checker reads the working copies of indexed paths so it
can catch an edited file before commit. An unpacked source distribution scans
its distributed files. Public CT references marked `source_only` are omitted
from the source distribution by design.

For JSON, `observation_sha256` identifies the bytes outside string tokens,
including numeric spellings, whitespace and observation order. In Markdown
and plain text it covers the full published text after prefix replacement.
The writer refuses changed source identities. It does not update a digest to
accept an edited measurement.

## How to interpret historical artifact indexes

The published `benchmarks/results/*/artifact-index.json` files have redacted
directory fields. The indexed hashes and byte counts still describe the
archived originals. Use the manifest for the SHA-256 of each public copy. For
compressed streams the manifest also identifies the uncompressed public bytes.

The historical deployment plan digest starts with `d807983c` and its public
copy with `ff049505`. The historical 2D dimension binding starts with `36730dda`
and its public copy with `2efe2d20`. Use the full digest of the exact local
file when reviewing a fresh run. A new run cannot replace the original.

Public derivative receipts document past execution; they are not replacement
runtime configurations. Reproduction uses the maintained tools with explicit
input, interpreter, work-directory and output arguments.
