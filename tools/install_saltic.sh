#!/usr/bin/env bash
# Saltic для агентов и CI (ZEP-48). Ставит закреплённую версию в .cache/saltic/:
#   sdk/      — архив релиза (soul/ — модули io, core…; компилятор ищет их по SALTIC_HOME)
#   compiler  — родной x86-64 компилятор с полки того же тега (в архиве его нет, ZEP-49)
#   saltic    — обёртка: SALTIC_HOME=sdk, дальше аргументы компилятора как есть
# Печатает путь к обёртке. Новая версия: VERSION и обе суммы разом.
set -euo pipefail

VERSION="357-110-426"
SDK_SHA256="2d1d6d953a93adc3a05a37afcd3fc3fc3b85d5067c21bec4ec0ee3a1f938e56d"
COMPILER_SHA256="a0fff46f5c23e6ee35974cc6f5566ce21c44084bfc84139ab0b641ee1caa4ff7"

tag="v${VERSION//-/.}"
root="$(cd "$(dirname "$0")/.." && pwd)"
dir="$root/.cache/saltic"
sdk_url="https://github.com/zephyr-m/saltic/releases/download/$tag/saltic-$VERSION.tar.gz"
compiler_url="https://raw.githubusercontent.com/zephyr-m/saltic/$tag/bootstrap/saltic-$VERSION-compiler-x86_64-linux"

if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "install_saltic: нужен Linux x86-64, здесь $(uname -sm)" >&2
    exit 1
fi

if [[ -f "$dir/installed" && "$(cat "$dir/installed")" == "$VERSION $SDK_SHA256 $COMPILER_SHA256" ]]; then
    echo "$dir/saltic"
    exit 0
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

fetch() {  # url, sha256, куда
    curl -sSfL --retry 4 -o "$3" "$1"
    if ! echo "$2  $3" | sha256sum -c --status; then
        echo "install_saltic: sha256 не совпал для $1" >&2
        exit 1
    fi
}

fetch "$sdk_url" "$SDK_SHA256" "$work/sdk.tar.gz"
fetch "$compiler_url" "$COMPILER_SHA256" "$work/compiler"
mkdir -p "$work/sdk"
tar -xzf "$work/sdk.tar.gz" -C "$work/sdk" --strip-components=1
rm "$work/sdk.tar.gz"
chmod +x "$work/compiler"
cat > "$work/saltic" <<'WRAP'
#!/usr/bin/env bash
here="$(cd "$(dirname "$0")" && pwd)"
SALTIC_HOME="$here/sdk" exec "$here/compiler" "$@"
WRAP
chmod +x "$work/saltic"
echo "$VERSION $SDK_SHA256 $COMPILER_SHA256" > "$work/installed"

rm -rf "$dir"
mkdir -p "$(dirname "$dir")"
mv "$work" "$dir"
trap - EXIT
echo "$dir/saltic"
