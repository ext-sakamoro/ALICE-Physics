#!/bin/sh
# one start of one body: bare.sh <start> <whole|band> <pull>, with the pulls the search chose
set -e
at="out/$3-$2-$1"
/usr/bin/time -f "TIME start $1 body $2 pull $3: %e s, %U s of one core" ./ladder "$1-$1" "$2" "$at" bare "$(cat "picks/$3-$2.txt")" --pull "$3" --brake off > "$at.txt"
