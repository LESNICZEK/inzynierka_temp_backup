#!/bin/sh
# Stage a fresh archive. Keep observations made in a previous extracted installation.
set -eu
[ "$#" -eq 3 ] || { echo "Expected a single application executable" >&2; exit 1; }
os=$1
exe=leduc
case "$os" in linux) ;; windows) exe=leduc.exe ;; *) exit 1 ;; esac
mkdir -p bin
stage=$(mktemp -d "bin/.stage-$os.XXXXXX")
trap 'rm -rf "$stage"' EXIT
dir="$stage/$os"
mkdir "$dir"
cp "$2" "$dir/$exe"
chmod +x "$dir/$exe"
cp -R AGENTS PREDICTORS_MEMORY TREE_MODELS SIMULATIONS games.jsonl games.jsonl.trees TUTORIAL.md cheatsheet.txt "$dir/"
cp tests/deals.json "$dir/AGENTS/DOCUMENTATION/deals.json"
printf 'Host: %s\nBuild target: %s\nPrivate research data included.\n' "$3" "$os" > "$dir/BUILD.txt"
if [ "$os" = linux ]; then
    (cd "$dir" && ./leduc --help)
fi
(cd "$stage" && bsdtar -acf "$os.zip" "$os" && bsdtar -tf "$os.zip" >/dev/null)
if [ -d "bin/$os" ]; then
    # Application and documentation may change. Existing user data always wins.
    cp -Rn "$dir/." "bin/$os/"
    cp -R "$dir/AGENTS/." "bin/$os/AGENTS/"
    for file in "$exe" BUILD.txt TUTORIAL.md cheatsheet.txt; do
        mv -f "$dir/$file" "bin/$os/$file"
    done
else
    mv "$dir" "bin/$os"
fi
mv -f "$stage/$os.zip" "bin/$os.zip"
echo "Built bin/$os/$exe and bin/$os.zip"
