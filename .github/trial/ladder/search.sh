#!/bin/sh
# the pulls for one body without the soft landing: search.sh <pull> <whole|band>
set -e
./ladder 1-4 "$2" out/none search --pull "$1" --brake off > "found-$1-$2.txt"
grep -q '^pairs missed 0$' "found-$1-$2.txt"
test "$(grep -c '^PICK' "found-$1-$2.txt")" = 7
grep '^PICK' "found-$1-$2.txt" | cut -d' ' -f2 | paste -sd, - > "picks/$1-$2.txt"
