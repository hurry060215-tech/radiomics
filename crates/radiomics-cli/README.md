# ov-radiomics-cli

The `radiomics` executable provides file-based image extraction, table handling,
training, prediction, evaluation and survival analysis through the shared
Rust core. It runs without a Python interpreter.

From the repository root, run `cargo run --locked -p ov-radiomics-cli -- --help`.
To package this crate together with its local core, use
`cargo package --workspace --locked` on a recent stable Cargo. See
[native package preparation](https://github.com/hurry060215-tech/radiomics/blob/main/docs/native-package-assets.md)
for the full procedure with self-contained test fixtures.

The software license is MIT. Consult the [research guide](https://hurry060215-tech.github.io/radiomics/latest/)
for supported workflows and software validation limits.
