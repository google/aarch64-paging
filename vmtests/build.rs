// Copyright 2026 The aarch64-paging Authors.
// This project is dual-licensed under Apache 2.0 and MIT terms.
// See LICENSE-APACHE and LICENSE-MIT for details.

fn main() {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    // The linker script of `aarch64-rt`, which lays out the image, and ours, which says where.
    println!("cargo:rustc-link-arg-bins=-Timage.ld");
    println!("cargo:rustc-link-arg-bins=-T{dir}/memory.ld");
    println!("cargo:rerun-if-changed=memory.ld");
}
