#!/usr/bin/env bash
# Tests that linux/setup.sh keeps the prefix's winetricks.log when a forced
# d3dcompiler_47 repair fails or is cut short by a signal. setup.sh takes the
# recorded verb out of the log so that winetricks does not skip the repair. If
# the repair then fails, the DLL is still in place, so a later setup skips the
# install and the verb would never be recorded again: the log has to come back
# as it was.
#
# winetricks and umu-run are stand-ins on a private PATH, and setup.sh runs
# under `env -i`: nothing is downloaded and no real prefix is touched.
#
#   ./linux/tests/setup-d3dcompiler.sh
#
# LINUX_SRC=<dir with setup.sh and common.sh> tests another copy of the scripts.
#
# No `set -e`: a failed assertion must not stop the ones after it.
set -uo pipefail

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LINUX_SRC="${LINUX_SRC:-$TESTS_DIR/..}"

WORK="$(cd "$(mktemp -d)" && pwd -P)"
cleanup() {
  [[ -z "${KEEP:-}" ]] || { echo "kept $WORK" >&2; return; }
  rm -rf "$WORK"
}
trap cleanup EXIT

FAILED=0

fail() {
  printf 'FAIL: %s\n' "$1" >&2
  FAILED=1
}

assert_eq() {
  local what="$1" expected="$2" actual="$3"
  if [[ "$expected" == "$actual" ]]; then
    printf 'ok: %s\n' "$what"
  else
    fail "$what"
    printf '  expected: %s\n  actual:   %s\n' "$expected" "$actual" >&2
  fi
}

# --- the private PATH -------------------------------------------------------

BIN="$WORK/bin"
mkdir -p "$BIN"
for tool in bash env dirname basename mkdir mktemp rm sed grep head stat wc \
  sha256sum cut realpath readlink cp mv cat tr sort; do
  path="$(command -v "$tool" 2>/dev/null || true)"
  [[ "$path" == /* ]] && ln -s "$path" "$BIN/$tool"
done

# winetricks: records its arguments, its prefix, whether its standard input
# was at end of file (setup.sh closes it so that a checksum prompt is
# declined), and the prefix's log as it found it: $LOG/during.verb says
# whether d3dcompiler_47 was still recorded. Then, with $WT_FAIL set, it fails
# before touching the DLL, with 3 rather than 1 so that a setup.sh exiting 1
# on any failure does not pass for one that passes winetricks' status on.
# With $WT_SIGNAL set, it sends that signal to setup.sh and then to itself, as
# a closed terminal or a dropped SSH session does to both. Otherwise it records
# the verb, as winetricks does after an install.
cat > "$BIN/winetricks" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" > "$LOG/winetricks.args"
printf '%s\n' "$WINEPREFIX" > "$LOG/winetricks.prefix"
printf '%s|%s|%s\n' "${WINE:-unset}" "${WINESERVER:-unset}" "$(command -v wine || echo none)" > "$LOG/winetricks.wine"
if IFS= read -r line; then
  printf 'open: %s\n' "$line" > "$LOG/winetricks.stdin"
else
  printf 'eof\n' > "$LOG/winetricks.stdin"
fi
if [[ ! -e "$WINEPREFIX/winetricks.log" ]]; then
  echo "no log" > "$LOG/during.verb"
elif grep -Fxq d3dcompiler_47 "$WINEPREFIX/winetricks.log"; then
  echo present > "$LOG/during.verb"
else
  echo absent > "$LOG/during.verb"
fi
[[ -e "$WINEPREFIX/winetricks.log" ]] && cp "$WINEPREFIX/winetricks.log" "$LOG/during.log"
[[ -z "${WT_FAIL:-}" ]] || exit 3
if [[ -n "${WT_SIGNAL:-}" ]]; then
  kill -s "$WT_SIGNAL" "$PPID"
  kill -s "$WT_SIGNAL" "$$"
fi
printf 'd3dcompiler_47\n' >> "$WINEPREFIX/winetricks.log"
EOF

# umu-run: setup.sh calls it only to create a prefix, and every prefix here
# is already initialized.
cat > "$BIN/umu-run" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$LOG/umu.calls"
EOF
# Only the stubs written here: the links point at the system's own tools.
find "$BIN" -maxdepth 1 -type f -exec chmod +x {} +

# --- a checkout and prefixes setup.sh can run on ------------------------------

REL="$WORK/rel"
mkdir -p "$REL/linux" "$WORK/proton" "$WORK/home"
cp "$LINUX_SRC/setup.sh" "$LINUX_SRC/common.sh" "$REL/linux/"
printf 'proton\n' > "$WORK/proton/proton"
# A prompt that read setup.sh's standard input would get a yes.
printf 'y\ny\ny\n' > "$WORK/yes"

# prefix <name> [nodll] : an initialized prefix, as in linux/tests/inhibit-idle.sh,
# holding a working native compiler (1,000,000 bytes, neither Wine's builtin
# nor the 2013 DLL) unless `nodll`. Sets $DATA (LARP_HOME) and $PFX (the
# Wine prefix setup.sh hands winetricks).
prefix() {
  DATA="$WORK/data-$1"
  PFX="$DATA/pfx/pfx"
  mkdir -p "$PFX/drive_c/windows/system32"
  printf 'reg\n' > "$PFX/system.reg"
  if [[ "${2:-}" != nodll ]]; then
    truncate -s 1000000 "$PFX/drive_c/windows/system32/d3dcompiler_47.dll"
  fi
}

# run_setup <name> [VAR=value ...] -- [setup.sh args...]
# Runs setup.sh under `env -i` on the prefix in $DATA, with a fresh $LOG;
# leaves its exit code in $RC and its standard error in $LOG/err.
run_setup() {
  local name="$1"
  shift
  local -a envs=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do
    envs+=("$1")
    shift
  done
  shift
  LOG="$WORK/log-$name"
  mkdir -p "$LOG"
  env -i PATH="$BIN" HOME="$WORK/home" LARP_HOME="$DATA" \
    LARP_LINUX_CONFIG=/dev/null LARP_NO_NIX_AUTO=1 LARP_LINUX_GPU=amd \
    PROTONPATH="$WORK/proton" LOG="$LOG" \
    "${envs[@]}" \
    bash "$REL/linux/setup.sh" --skip-fsr "$@" < "$WORK/yes" > "$LOG/out" 2> "$LOG/err"
  RC=$?
}

lines() { [[ -e "$1" ]] && tr '\n' '|' < "$1" || echo missing; }
same() { cmp -s "$1" "$2" && echo identical || echo differs; }
called() { [[ -e "$LOG/winetricks.args" ]] && echo yes || echo no; }
# Copies of the log that setup.sh left beside it.
leftovers() { find "$PFX" -maxdepth 1 -name 'winetricks.log?*' | wc -l | tr -d ' '; }
verb_count() { grep -cFx d3dcompiler_47 "$PFX/winetricks.log"; }

# The log of a prefix that has had other verbs installed around the compiler.
# The compiler sits between them, so that a log rebuilt by appending the
# verb again would differ from the original.
LOG_WITH_VERB=$'vcrun2019\nd3dcompiler_47\ncorefonts\n'
LOG_WITHOUT_VERB=$'vcrun2019\ncorefonts\n'

# --- 1: a forced repair that fails keeps the record --------------------------

prefix forced-fail
printf '%s' "$LOG_WITH_VERB" > "$PFX/winetricks.log"
cp -p "$PFX/winetricks.log" "$WORK/before-forced-fail"
run_setup forced-fail WT_FAIL=1 -- --force-d3dcompiler
assert_eq "failed repair: setup exits with winetricks' status" "3" "$RC"
assert_eq "failed repair: winetricks ran the compiler verb alone" "d3dcompiler_47" "$(cat "$LOG/winetricks.args" 2>/dev/null)"
assert_eq "failed repair: winetricks ran on the prefix" "$PFX" "$(cat "$LOG/winetricks.prefix" 2>/dev/null)"
assert_eq "failed repair: winetricks' standard input is closed" "eof" "$(cat "$LOG/winetricks.stdin" 2>/dev/null)"
assert_eq "failed repair: the verb is not recorded while winetricks runs" "absent" "$(cat "$LOG/during.verb" 2>/dev/null)"
assert_eq "failed repair: only the verb is taken out while winetricks runs" "vcrun2019|corefonts|" "$(lines "$LOG/during.log")"
assert_eq "failed repair: the log is restored, entries in order" "vcrun2019|d3dcompiler_47|corefonts|" "$(lines "$PFX/winetricks.log")"
assert_eq "failed repair: the log is byte for byte the original" "identical" "$(same "$WORK/before-forced-fail" "$PFX/winetricks.log")"
assert_eq "failed repair: no copy of the log is left behind" "0" "$(leftovers)"
assert_eq "failed repair: setup says winetricks failed, and nothing else on stderr" \
  "error: winetricks d3dcompiler_47 failed (exit 3)." "$(cat "$LOG/err")"

# The later ordinary setup the review described: the DLL is present, so it
# skips the install and must find the record where it was.
run_setup forced-fail-again --
assert_eq "setup after the failed repair: succeeds" "0" "$RC"
assert_eq "setup after the failed repair: skips winetricks, the DLL is present" "no" "$(called)"
assert_eq "setup after the failed repair: the verb is still recorded" "identical" "$(same "$WORK/before-forced-fail" "$PFX/winetricks.log")"

# --- 2: a forced repair that succeeds records the verb once ------------------

prefix forced-ok
printf '%s' "$LOG_WITH_VERB" > "$PFX/winetricks.log"
run_setup forced-ok -- --force-d3dcompiler
assert_eq "successful repair: setup succeeds" "0" "$RC"
assert_eq "successful repair: winetricks ran" "yes" "$(called)"
assert_eq "successful repair: the verb is not recorded while winetricks runs" "absent" "$(cat "$LOG/during.verb" 2>/dev/null)"
assert_eq "successful repair: the verb is recorded exactly once" "1" "$(verb_count)"
assert_eq "successful repair: the other verbs stay, in order" "vcrun2019|corefonts|d3dcompiler_47|" "$(lines "$PFX/winetricks.log")"
assert_eq "successful repair: no copy of the log is left behind" "0" "$(leftovers)"

# --- 3: no recorded verb, and winetricks fails -------------------------------

# A forced repair in a prefix whose log never recorded the compiler.
prefix noverb-forced
printf '%s' "$LOG_WITHOUT_VERB" > "$PFX/winetricks.log"
cp -p "$PFX/winetricks.log" "$WORK/before-noverb-forced"
run_setup noverb-forced WT_FAIL=1 -- --force-d3dcompiler
assert_eq "no verb, forced: setup exits with winetricks' status" "3" "$RC"
assert_eq "no verb, forced: winetricks ran" "yes" "$(called)"
assert_eq "no verb, forced: the log is byte for byte the original" "identical" "$(same "$WORK/before-noverb-forced" "$PFX/winetricks.log")"
assert_eq "no verb, forced: no copy of the log is made" "0" "$(leftovers)"
assert_eq "no verb, forced: setup says winetricks failed, and nothing else on stderr" \
  "error: winetricks d3dcompiler_47 failed (exit 3)." "$(cat "$LOG/err")"

# A first install: no compiler and no winetricks.log yet.
prefix noverb-first nodll
run_setup noverb-first WT_FAIL=1 --
assert_eq "first install fails: setup exits with winetricks' status" "3" "$RC"
assert_eq "first install fails: winetricks ran" "yes" "$(called)"
assert_eq "first install fails: winetricks found no log" "no log" "$(cat "$LOG/during.verb" 2>/dev/null)"
assert_eq "first install fails: setup leaves no log, empty or not" "missing" "$(lines "$PFX/winetricks.log")"
assert_eq "first install fails: no copy of the log is made" "0" "$(leftovers)"
assert_eq "first install fails: setup says winetricks failed, and nothing else on stderr" \
  "error: winetricks d3dcompiler_47 failed (exit 3)." "$(cat "$LOG/err")"

# --- 4: a signal during the repair keeps the record --------------------------

# A closed terminal or a dropped SSH session signals setup.sh and winetricks
# together while the verb is out of the log. INT is not sent: a setup.sh
# killed by it would stop this script too, rather than fail an assertion.
for sig in HUP:129 TERM:143; do
  sig_name="${sig%:*}"
  prefix "signal-$sig_name"
  printf '%s' "$LOG_WITH_VERB" > "$PFX/winetricks.log"
  cp -p "$PFX/winetricks.log" "$WORK/before-signal-$sig_name"
  run_setup "signal-$sig_name" WT_SIGNAL="$sig_name" -- --force-d3dcompiler
  assert_eq "$sig_name during the repair: setup exits with 128 + the signal's number" "${sig#*:}" "$RC"
  assert_eq "$sig_name during the repair: the verb is not recorded while winetricks runs" "absent" "$(cat "$LOG/during.verb" 2>/dev/null)"
  assert_eq "$sig_name during the repair: the log is byte for byte the original" "identical" "$(same "$WORK/before-signal-$sig_name" "$PFX/winetricks.log")"
  assert_eq "$sig_name during the repair: no copy of the log is left behind" "0" "$(leftovers)"
done

# --- 5: winetricks runs Proton's Wine ---------------------------------------

# The private PATH has no wine, as on Bazzite or SteamOS (#6851): winetricks
# must be handed the Proton's own wine and wineserver, and find them on PATH.
mkdir -p "$WORK/proton/files/bin"
for tool in wine wineserver; do
  printf '#!/usr/bin/env bash\n' > "$WORK/proton/files/bin/$tool"
  chmod +x "$WORK/proton/files/bin/$tool"
done
PB="$WORK/proton/files/bin"
prefix proton-wine nodll
run_setup proton-wine --
assert_eq "Proton's Wine: setup succeeds" "0" "$RC"
assert_eq "Proton's Wine: winetricks gets Proton's wine and wineserver, first on PATH" \
  "$PB/wine|$PB/wineserver|$PB/wine" "$(cat "$LOG/winetricks.wine" 2>/dev/null)"

# A WINE the user set is theirs to choose.
prefix user-wine nodll
run_setup user-wine WINE=/opt/mywine/bin/wine --
assert_eq "user's WINE: setup succeeds" "0" "$RC"
assert_eq "user's WINE: kept, and Proton's Wine is not added" \
  "/opt/mywine/bin/wine|unset|none" "$(cat "$LOG/winetricks.wine" 2>/dev/null)"
rm -rf "$WORK/proton/files"

if [[ "$FAILED" -ne 0 ]]; then
  printf '\nsetup-d3dcompiler: FAILED\n' >&2
  exit 1
fi
printf '\nsetup-d3dcompiler: all cases passed\n'
