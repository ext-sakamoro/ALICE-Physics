#!/bin/sh
# one part: part.sh <first-last start> <whole|band>
exec ./ladder "$1" "$2" "out/$2-$1" ladder > "out/$2-$1.txt"
