#!/bin/sh
# one part with the soft landing and the old pulls: control.sh <first-last start> <whole|band>
exec ./ladder "$1" "$2" "new/$2-$1" release "$(cat "picks/old-$2.txt")" --pull 85 --brake on > "new/$2-$1.txt"
