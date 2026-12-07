//! Precompile `terminal.contract` into `$OUT_DIR/terminal.plan` and generate
//! product-scoped terminal links at build time.

use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=terminal.contract");
    let plan = contract::compile_path_terminal(Path::new("terminal.contract"))
        .unwrap_or_else(|errs| panic!("compile terminal.contract failed: {errs:?}"));
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    std::fs::write(out_dir.join("terminal.plan"), plan.encode())
        .expect("write precompiled terminal.plan");
    let links = exact_core_link::emit_terminal_module(&plan)
        .unwrap_or_else(|err| panic!("emit terminal links failed: {err}"));
    std::fs::write(out_dir.join("terminal_links.rs"), links)
        .expect("write generated terminal_links.rs");
}
