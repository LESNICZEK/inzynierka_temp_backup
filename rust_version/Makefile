export CARGO_HOME ?= $(CURDIR)/target/cargo
export XWIN_CACHE_DIR ?= $(CURDIR)/target/xwin
export PATH := $(CARGO_HOME)/bin:$(PATH)

.DEFAULT_GOAL := linux
.PHONY: test cli linux windows bundles appimage
WIN := x86_64-pc-windows-msvc
DESKTOP := --locked --manifest-path desktop/Cargo.toml

test:
	cargo fmt --all --check
	cargo fmt --manifest-path desktop/Cargo.toml --check
	cargo test --locked
	node --check ui/app.js
	node tests/ui.mjs

cli: test
	cargo build --release --locked

linux: test
	cargo build --release $(DESKTOP)
	sh package.sh linux desktop/target/release/leduc Tauri

windows: test
	cargo xwin build --release $(DESKTOP) --target $(WIN)
	sh package.sh windows desktop/target/$(WIN)/release/leduc.exe Tauri

bundles: linux windows

appimage: test
	cd desktop && cargo tauri build --bundles appimage
	sh package.sh linux desktop/target/release/bundle/appimage/*.AppImage AppImage
