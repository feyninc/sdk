#!/bin/sh
# Installs the feyn CLI: curl -fsSL https://feyn.ai/install.sh | sh
#   FEYN_VERSION=v0.1.0       a specific release (default: latest)
#   FEYN_INSTALL_DIR=DIR      where to put the binary (default: ~/.feyn/bin)
#   FEYN_NO_MODIFY_PATH=1     don't add the directory to your shell profile
set -eu

BASE_URL="${FEYN_DOWNLOAD_URL:-https://feyn.ai/cli}"
VERSION="${FEYN_VERSION:-latest}"
INSTALL_DIR="${FEYN_INSTALL_DIR:-$HOME/.feyn/bin}"

fail() {
  echo "error: $*" >&2
  exit 1
}

need() {
  command -v "$1" >/dev/null 2>&1 || fail "$1 is required"
}

download() {
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -fsSL "$1" -o "$2"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --https-only "$1" -O "$2"
  else
    fail "curl or wget is required"
  fi
}

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    fail "sha256sum or shasum is required"
  fi
}

case "$(uname -s)" in
  Darwin) os=apple-darwin ;;
  Linux) os=unknown-linux-gnu ;;
  *) fail "unsupported OS $(uname -s); on Windows run: irm https://feyn.ai/install.ps1 | iex" ;;
esac
case "$(uname -m)" in
  x86_64 | amd64) arch=x86_64 ;;
  arm64 | aarch64) arch=aarch64 ;;
  *) fail "unsupported CPU $(uname -m)" ;;
esac
if [ "$os" = apple-darwin ] && [ "$arch" = x86_64 ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = 1 ]; then
  arch=aarch64
fi

need tar
need mktemp
archive="feyn-cli-$arch-$os.tar.gz"
url="$BASE_URL/$VERSION/$archive"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "Downloading $url"
download "$url" "$tmp/$archive" || fail "could not download $url"
download "$url.sha256" "$tmp/$archive.sha256" || fail "could not download $url.sha256"
expected="$(cut -d' ' -f1 <"$tmp/$archive.sha256")"
actual="$(sha256 "$tmp/$archive")"
[ "$expected" = "$actual" ] || fail "checksum mismatch for $archive"

tar -xzf "$tmp/$archive" -C "$tmp"
binary="$(find "$tmp" -type f -name feyn | head -n 1)"
[ -n "$binary" ] || fail "no feyn binary in $archive"
mkdir -p "$INSTALL_DIR"
install -m 755 "$binary" "$INSTALL_DIR/feyn" 2>/dev/null || {
  cp "$binary" "$INSTALL_DIR/feyn"
  chmod 755 "$INSTALL_DIR/feyn"
}
echo "Installed $("$INSTALL_DIR/feyn" --version) to $INSTALL_DIR/feyn"

case ":$PATH:" in
  *":$INSTALL_DIR:"*) exit 0 ;;
esac
line="export PATH=\"$INSTALL_DIR:\$PATH\""
if [ "${FEYN_NO_MODIFY_PATH:-0}" = 1 ]; then
  echo "Add $INSTALL_DIR to your PATH: $line"
  exit 0
fi
case "$(basename "${SHELL:-sh}")" in
  zsh) profile="${ZDOTDIR:-$HOME}/.zshrc" ;;
  bash) if [ "$os" = apple-darwin ]; then profile="$HOME/.bash_profile"; else profile="$HOME/.bashrc"; fi ;;
  fish) profile="$HOME/.config/fish/conf.d/feyn.fish"; line="fish_add_path \"$INSTALL_DIR\"" ;;
  *) profile="$HOME/.profile" ;;
esac
mkdir -p "$(dirname "$profile")"
if ! grep -qsF "$line" "$profile"; then
  printf '\n# feyn\n%s\n' "$line" >>"$profile"
fi
echo "Added $INSTALL_DIR to PATH in $profile. Open a new terminal, or run: $line"
