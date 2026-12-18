#!/usr/bin/env bash
# Дымовая проверка Saltic (ZEP-48): поставить компилятор, собрать hello, сверить вывод.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
saltic="$("$here/../install_saltic.sh")"
out="$(mktemp -d)/hello"
"$saltic" "$here/hello.saltic" "$out" 134217728 x86_64 >&2
got="$("$out")"
want="maggot: saltic жив"
if [[ "$got" != "$want" ]]; then
    echo "saltic smoke: ждал «$want», получил «$got»" >&2
    exit 1
fi
echo "saltic smoke: ok"
