#!/bin/sh
# one part: release.sh <first-last start> <whole|band>, with the pulls the search chose
exec ./ladder "$1" "$2" "out/$2-$1" release "$(cat "picks-$2.txt")" > "out/$2-$1.txt"
