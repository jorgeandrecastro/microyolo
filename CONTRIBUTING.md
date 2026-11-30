# Contributing to microyolo

Thanks for your interest! Contributions of all kinds are welcome: bug
reports, new output layouts, documentation, benchmarks on real hardware.

## Ground rules

* The crate must stay `#![no_std]`, allocation-free and `#![forbid(unsafe_code)]`.
* **No floating point** in the library code (`f32` / `f64` are allowed in
  tests and examples only, never in `src/` outside `#[cfg(test)]`).
* Keep the public API small and documented (`#![warn(missing_docs)]`).
* Prefer integer arithmetic that is cheap on Cortex-M0/M0+ (no 64-bit division
  in hot loops, no large lookup tables unless behind a feature flag).

## Workflow

```sh
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release --target thumbv6m-none-eabi   # needs: rustup target add thumbv6m-none-eabi
```

Open a pull request against `main` with a short description of the change and
tests covering it.

## License of contributions

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this work by you, as defined in the Apache-2.0
license, shall be dual licensed as `MIT OR Apache-2.0`, without any
additional terms or conditions.
