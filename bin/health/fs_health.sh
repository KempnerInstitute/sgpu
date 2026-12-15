#!/bin/bash
set -uo pipefail

WINDOW_MIN=60
CMD_TIMEOUT=25
LAT_WARN_MS=1000
LAT_CRIT_MS=5000
CAP_WARN=85
CAP_CRIT=95
FLAP_WARN=1
FLAP_CRIT=3
SHOW_PROCS=1
ALL_USERS=0
ALL_NFS=0
ALL_FS=0
MINE=0
PROBE_TIMEOUT=5
INCLUDE_HOME=1
ONLY_FS=""
PROC_USER="${USER:-$(id -un)}"
MOUNTS="${FS_HEALTH_MOUNTS:-/proc/mounts}"

NET_FSTYPES=" ceph fuse.ceph beegfs panfs gpfs glusterfs fuse.glusterfs cifs smb3 9p "
DISK_FSTYPES=" xfs ext2 ext3 ext4 btrfs zfs f2fs jfs reiserfs vfat exfat ntfs3 iso9660 "

usage() {
    cat <<'EOF'
Usage: fs_health.sh [options]

Read-only health check for Lustre and NFS filesystems, written for the FAS RC
clusters (Lustre, and VAST over NFS) and usable on other sites. It answers "is the
storage sick, and is it wedging my processes?", which lfs df and quota do not:
mount responsiveness, per-target connection state, server flapping, capacity, and
processes stuck in uninterruptible sleep on each filesystem. It never walks a
filesystem and needs no privileges, so it is safe on a login node. Each command
that can block on a filesystem gets the timeout of -t and SIGKILL 2 seconds after
it, and the script stops waiting for one that not even SIGKILL ends. The output of
those commands goes to a temporary directory in TMPDIR (/tmp when unset), so keep
TMPDIR off the filesystems being checked.

  -w, --window MIN    look-back window for flaps and kernel log errors (default 60)
  -f, --fs PATH       check only this mountpoint (repeatable, any type)
  -t, --timeout SEC   per-command timeout (default 25), then SIGKILL 2s later
  -a, --all           check every real filesystem mounted here: all Lustre, all
                      NFS anywhere (not only under /n), other network filesystems
                      (GlusterFS, Ceph, BeeGFS, GPFS, CIFS) and local disks.
                      Pseudo filesystems (tmpfs, autofs, proc and so on) are skipped.
  -m, --mine, --me    only the filesystems you have storage on: your home, plus
                      any mount holding a directory named after you or one of
                      your Unix groups (<mount>/<group> or <mount>/LABS/<group>).
                      Widens the search to every NFS mount under /n first, then
                      keeps yours; add --all to search everything. A mount that
                      does not answer the probe in time is kept rather than
                      dropped, because a stalled filesystem is the one you most
                      need to see.
      --all-nfs       include every NFS mount under /n, not only VAST and your home
      --all-users     report stuck processes for all users, not only you
      --no-procs      skip the stuck-process scan
      --no-home       skip your home directory
  -h, --help          this message

Default scope is every Lustre mount, the VAST views (NFS mounts served by
netscratch-data01, as on FAS RC) and your own home. --all widens that to
everything, and --mine narrows it to the storage you have. Expect a slower run
under --all on a login node with many NFS mounts.

Each finding is one line that starts with OK, WARN, CRIT or - (information). Set
SGPU_SUPPORT_CONTACT to the address or team that should hear about critical
findings, and an unhealthy summary names it. Set FS_HEALTH_MOUNTS to a file in
the format of /proc/mounts to read the mounts from it instead.

A check that cannot run, because lctl, lfs or df is missing, fails, does not
answer or gives no usable answer, is critical: a mount is never reported healthy
unchecked. A mountpoint named with -f that is not mounted is critical when
another one named is checked; when none of them is mounted, the script exits 1
as no filesystem matched.

Exit: 0 healthy, 1 warnings or no filesystem matched, 2 critical, 64 for an
unknown option.
EOF
}

declare -a WANT_FS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -w|--window)  WINDOW_MIN="$2"; shift 2 ;;
        -f|--fs)      want=${2%/}; [[ "$2" == / ]] && want=/; WANT_FS+=("$want"); shift 2 ;;
        -t|--timeout) CMD_TIMEOUT="$2"; shift 2 ;;
        -a|--all)     ALL_FS=1; shift ;;
        -m|--mine|--me) MINE=1; ALL_NFS=1; shift ;;
        --all-nfs)    ALL_NFS=1; shift ;;
        --all-users)  ALL_USERS=1; shift ;;
        --no-procs)   SHOW_PROCS=0; shift ;;
        --no-home)    INCLUDE_HOME=0; shift ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 64 ;;
    esac
done
[[ ${#WANT_FS[@]} -gt 0 ]] && ONLY_FS="${WANT_FS[*]}"

if [[ -t 1 ]]; then
    R=$'\e[31m'; Y=$'\e[33m'; G=$'\e[32m'; B=$'\e[1m'; D=$'\e[2m'; N=$'\e[0m'
else
    R=""; Y=""; G=""; B=""; D=""; N=""
fi

WORST=0
note()  { printf '  %s%-8s%s %s\n' "$G" "OK"   "$N" "$1"; }
warn()  { printf '  %s%-8s%s %s\n' "$Y" "WARN" "$N" "$1"; (( WORST < 1 )) && WORST=1; return 0; }
crit()  { printf '  %s%-8s%s %s\n' "$R" "CRIT" "$N" "$1"; WORST=2; return 0; }
info()  { printf '  %s%-8s%s %s\n' "$D" "-"    "$N" "$1"; }
head2() { printf '\n%s%s%s\n' "$B" "$1" "$N"; }

KILL_AFTER=2
SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/fs_health.XXXXXX") || {
    crit "no temporary directory could be made in ${TMPDIR:-/tmp}, so nothing was checked"
    exit 2
}
trap 'rm -rf "$SCRATCH"' EXIT
BOUNDED=""
CALLS=0

bounded() {
    local limit=$1 out rc
    shift
    out="$SCRATCH/$BASHPID.$(( CALLS++ ))"
    timeout -k "$KILL_AFTER" "$limit" "$@" >"$out" 2>/dev/null
    rc=$?
    BOUNDED=$(<"$out")
    return "$rc"
}

run() { bounded "$CMD_TIMEOUT" "$@"; }

NOW_EPOCH=$(date +%s)
UPTIME_SEC=$(awk '{print int($1)}' /proc/uptime)
CUTOFF_EPOCH=$(( NOW_EPOCH - WINDOW_MIN * 60 ))
CUTOFF_UPTIME=$(( UPTIME_SEC - WINDOW_MIN * 60 ))

HOME_MNT=""
if (( INCLUDE_HOME )) && [[ -n "${HOME:-}" ]]; then
    HOME_MNT=$(awk -v h="${HOME%/}/" '
        { m=$2; p=(m=="/" ? "/" : m "/")
          if (index(h, p)==1 && length(m) > length(best)) best=m }
        END { print best }' "$MOUNTS")
fi

EXPLICIT=$(( ${#WANT_FS[@]} > 0 ))
WIDE=$(( ALL_FS || EXPLICIT ))

requested() {
    local want
    for want in "${WANT_FS[@]}"; do [[ "$1" == "$want" ]] && return 0; done
    return 1
}

declare -a LUSTRE_MNT=() NFS_MNT=() NFS_SRC=() NFS_KIND=()
declare -a OTHER_MNT=() OTHER_SRC=() OTHER_KIND=() OTHER_TYPE=()
HOME_CHECKED=0
while read -r src mnt fstype _; do
    (( EXPLICIT )) && ! requested "$mnt" && continue
    case "$fstype" in
        lustre) LUSTRE_MNT+=("$mnt") ;;
        nfs|nfs4)
            local_kind=""
            if [[ "$src" == *netscratch-data01* ]]; then local_kind="VAST"
            elif [[ -n "$HOME_MNT" && "$mnt" == "$HOME_MNT" ]]; then local_kind="HOME"; HOME_CHECKED=1
            elif (( WIDE )); then local_kind="NFS"
            elif (( ALL_NFS )) && [[ "$mnt" == /n/* ]]; then local_kind="NFS"
            else continue
            fi
            NFS_MNT+=("$mnt"); NFS_SRC+=("$src"); NFS_KIND+=("$local_kind") ;;
        *)
            (( WIDE )) || continue
            other_kind=""
            if   [[ "$NET_FSTYPES"  == *" $fstype "* ]]; then other_kind="NETWORK"
            elif [[ "$DISK_FSTYPES" == *" $fstype "* ]]; then other_kind="LOCAL"
            elif (( EXPLICIT ));                        then other_kind="MOUNT"
            else continue
            fi
            OTHER_MNT+=("$mnt"); OTHER_SRC+=("$src")
            OTHER_KIND+=("$other_kind"); OTHER_TYPE+=("$fstype") ;;
    esac
done < <(awk '{print $1, $2, $3}' "$MOUNTS")

declare -a ALL_MNT=()
(( SHOW_PROCS )) && mapfile -t ALL_MNT < <(
    printf '%s\n' "${LUSTRE_MNT[@]}" "${NFS_MNT[@]}" "${OTHER_MNT[@]}" |
    awk 'NF && $0 != "/" && !seen[$0]++ { print length"\t"$0 }' | sort -rn | cut -f2-)

declare -A MINE_WHY=()
SKIPPED_NOT_MINE=0
MY_NAMES=""

mine_names_on() {
    local mnt=$1 root listing hits rc stalled=0
    for root in "$mnt/LABS" "$mnt"; do
        bounded "$PROBE_TIMEOUT" ls -U "$root"; rc=$?; listing=$BOUNDED
        (( rc == 124 || rc == 137 )) && { stalled=1; break; }
        (( rc == 0 )) || continue
        [[ -z "$listing" ]] && continue
        hits=$(awk -v names="$MY_NAMES" '
            BEGIN { n=split(names, a, "\n"); for (i=1; i<=n; i++) want[a[i]]=1 }
            $0 in want && !seen[$0]++ { printf "%s%s", sep, $0; sep=", " }
            END { print "" }' <<<"$listing")
        [[ -n "$hits" ]] && { echo "$hits"; return 0; }
    done
    (( stalled )) && return 2
    return 1
}

keep_mine() {
    local mnt=$1 kind=${2:-} src=${3:-} names rc
    [[ "$kind" == HOME ]] && { MINE_WHY["$mnt"]=""; return 0; }
    (( EXPLICIT ))       && { MINE_WHY["$mnt"]="named with -f"; return 0; }
    [[ "$src" == *rc_homes* ]] && return 1
    names=$(mine_names_on "$mnt"); rc=$?
    case "$rc" in
        0) MINE_WHY["$mnt"]="yours: $names"; return 0 ;;
        2) MINE_WHY["$mnt"]="kept without checking: did not answer within ${PROBE_TIMEOUT}s"
           return 0 ;;
        *) return 1 ;;
    esac
}

if (( MINE )); then
    MY_NAMES=$(printf '%s\n' "$PROC_USER" $(id -nG "$PROC_USER" 2>/dev/null) |
               grep -Ev '^(slurm_group_|srv-.*-pam$)' | awk 'NF && !seen[$0]++')
    SKIPPED_NOT_MINE=$(( ${#LUSTRE_MNT[@]} + ${#NFS_MNT[@]} + ${#OTHER_MNT[@]} ))

    declare -a K_MNT=() K_SRC=() K_KIND=() K_TYPE=()
    for m in "${LUSTRE_MNT[@]}"; do keep_mine "$m" LUSTRE && K_MNT+=("$m"); done
    LUSTRE_MNT=("${K_MNT[@]}")

    K_MNT=()
    for i in "${!NFS_MNT[@]}"; do
        keep_mine "${NFS_MNT[$i]}" "${NFS_KIND[$i]}" "${NFS_SRC[$i]}" || continue
        K_MNT+=("${NFS_MNT[$i]}"); K_SRC+=("${NFS_SRC[$i]}"); K_KIND+=("${NFS_KIND[$i]}")
    done
    NFS_MNT=("${K_MNT[@]}"); NFS_SRC=("${K_SRC[@]}"); NFS_KIND=("${K_KIND[@]}")

    K_MNT=(); K_SRC=(); K_KIND=(); K_TYPE=()
    for i in "${!OTHER_MNT[@]}"; do
        keep_mine "${OTHER_MNT[$i]}" "${OTHER_KIND[$i]}" "${OTHER_SRC[$i]}" || continue
        K_MNT+=("${OTHER_MNT[$i]}"); K_SRC+=("${OTHER_SRC[$i]}")
        K_KIND+=("${OTHER_KIND[$i]}"); K_TYPE+=("${OTHER_TYPE[$i]}")
    done
    OTHER_MNT=("${K_MNT[@]}"); OTHER_SRC=("${K_SRC[@]}")
    OTHER_KIND=("${K_KIND[@]}"); OTHER_TYPE=("${K_TYPE[@]}")

    SKIPPED_NOT_MINE=$(( SKIPPED_NOT_MINE
                         - ${#LUSTRE_MNT[@]} - ${#NFS_MNT[@]} - ${#OTHER_MNT[@]} ))
fi

examined() {
    local m
    for m in "${LUSTRE_MNT[@]}" "${NFS_MNT[@]}" "${OTHER_MNT[@]}"; do [[ "$m" == "$1" ]] && return 0; done
    return 1
}

declare -a UNCHECKED=()
for want in "${WANT_FS[@]}"; do examined "$want" || UNCHECKED+=("$want"); done

mine_note() { (( MINE )) && [[ -n "${MINE_WHY[$1]:-}" ]] && info "${MINE_WHY[$1]}"; return 0; }

probe_latency() {
    local mnt=$1 t0 t1
    t0=$(date +%s%N)
    if run stat -f -c '%T' "$mnt"; then
        t1=$(date +%s%N)
        echo $(( (t1 - t0) / 1000000 ))
    else
        echo -1
    fi
}

report_latency() {
    local mnt=$1 ms
    ms=$(probe_latency "$mnt")
    if (( ms < 0 )); then
        crit "$mnt unresponsive - stat -f did not return within ${CMD_TIMEOUT}s"
    elif (( ms >= LAT_CRIT_MS )); then
        crit "$mnt metadata latency ${ms}ms"
    elif (( ms >= LAT_WARN_MS )); then
        warn "$mnt metadata latency ${ms}ms"
    else
        note "$mnt responsive (${ms}ms)"
    fi
}

lustre_targets() {
    local fs=$1 kind=$2 param=$3
    run lctl get_param "${kind}.${fs}-*.${param}"
    awk -F= -v k="$kind" '
        $1 ~ /\./ { name=$1
                    sub("^" k "\\.", "", name)
                    sub(/\.[^.]+$/, "", name)
                    print name "\t" $2 }' <<<"$BOUNDED"
}

QUERIED=""

query() {
    local what=$1 rc
    shift
    run "$@"; rc=$?
    QUERIED=$BOUNDED
    if (( rc == 124 || rc == 137 )); then
        crit "$what could not be read: $1 did not answer within ${CMD_TIMEOUT}s"
    elif (( rc != 0 )); then
        crit "$what could not be read: $1 exited $rc"
    elif [[ -z "$QUERIED" ]]; then
        crit "$what could not be read: $1 gave no output"
    else
        return 0
    fi
    return 1
}

lustre_report() {
    local mnt=$1 fs
    fs=$(awk -v m="$mnt" '$2==m {n=$1; sub(/.*:\//,"",n); sub(/\/.*/,"",n); print n; exit}' "$MOUNTS")
    if [[ -z "$fs" ]]; then
        head2 "LUSTRE $mnt"
        crit "$mnt: no Lustre fsname in its mount source, so its targets were not checked"
        return
    fi

    head2 "LUSTRE $mnt  (fsname $fs)"
    mine_note "$mnt"
    report_latency "$mnt"
    if command -v lctl >/dev/null 2>&1; then
        lustre_connections "$fs"
    else
        crit "lctl is not installed here, so the Lustre connections of $mnt were not checked"
    fi
    if command -v lfs >/dev/null 2>&1; then
        lustre_capacity "$mnt"
    else
        crit "lfs is not installed here, so the capacity of $mnt was not checked"
    fi
    dmesg_scan "Lustre" "$fs"
}

lustre_connections() {
    local fs=$1 nid tgt st n flapout
    declare -A NIDOF=()
    while IFS=$'\t' read -r tgt nid; do
        [[ -n "$tgt" ]] && NIDOF["$tgt"]="$nid"
    done < <(lustre_targets "$fs" osc ost_conn_uuid)

    if query "the OST connections of $fs" lctl get_param "osc.${fs}-*.ost_server_uuid"; then
        local bad=0 total=0
        while IFS=$'\t' read -r tgt st; do
            [[ -z "$tgt" ]] && continue
            (( total++ ))
            case "$st" in FULL|IDLE) ;; *) (( bad++ )); crit "$tgt not connected: ${st:-unknown}" ;; esac
        done < <(awk '/^osc\./ { name=$0; sub(/^osc\./,"",name); value=name
                                 sub(/\.ost_server_uuid=.*$/,"",name); sub(/-osc-[0-9a-f]+$/,"",name)
                                 sub(/^[^=]*=/,"",value); count=split(value, part)
                                 if (count) print name "\t" part[count]
                                 next }
                      NF && name != "" { print name "\t" $NF }' <<<"$QUERIED")
        if (( total == 0 )); then
            crit "lctl listed no OST connection of $fs"
        elif (( bad == 0 )); then
            note "all $total OST connections currently FULL/IDLE"
        fi
    fi

    if query "the MDT connections of $fs" lctl get_param -n "mdc.${fs}-*.mds_server_uuid"; then
        local mdtbad=0 mdttot=0
        while read -r st; do
            (( mdttot++ )); [[ "$st" == FULL ]] || { (( mdtbad++ )); crit "MDT connection state $st"; }
        done < <(awk 'NF { print $NF }' <<<"$QUERIED")
        if (( mdttot == 0 )); then
            crit "lctl listed no MDT connection of $fs"
        elif (( mdtbad == 0 )); then
            note "all $mdttot MDT connections FULL"
        fi
    fi

    query "the OST connection histories of $fs" lctl get_param "osc.${fs}-*.state" || return 0
    if ! grep -q '^osc\.' <<<"$QUERIED"; then
        crit "lctl gave no OST connection history of $fs"
        return 0
    fi
    local histories why unread=0
    histories=$(lustre_histories <<<"$QUERIED")
    while IFS=$'\t' read -r tgt why; do
        (( unread++ ))
        if [[ "$tgt" == - ]]; then
            crit "the OST connection histories of $fs could not be read: $why"
        else
            crit "the connection history of $tgt could not be read: $why"
        fi
    done < <(awk -F'\t' '$1 == "UNREAD" { print $2 "\t" $3 }' <<<"$histories")
    flapout=$(awk -F'\t' '$1 == "DISCONN" { print $2 "\t" $3 }' <<<"$histories" | sort -rn)

    if [[ -n "$flapout" ]]; then
        declare -A PERNID=() ; local worstn=0
        while IFS=$'\t' read -r n tgt; do
            local key="${NIDOF[$tgt]:-unknown}"
            PERNID["$key"]=$(( ${PERNID[$key]:-0} + n ))
            (( n > worstn )) && worstn=$n
        done <<<"$flapout"
        for nid in "${!PERNID[@]}"; do
            if (( worstn >= FLAP_CRIT )); then
                crit "server $nid flapping: ${PERNID[$nid]} DISCONN events across its targets in last ${WINDOW_MIN}m"
            elif (( worstn >= FLAP_WARN )); then
                warn "server $nid unstable: ${PERNID[$nid]} DISCONN events in last ${WINDOW_MIN}m"
            fi
        done
        printf '           %saffected targets:%s %s\n' "$D" "$N" \
            "$(awk -F'\t' '{printf "%s ", $2}' <<<"$flapout" | sed 's/-osc-[0-9a-f]*//g' | cut -c1-100)"
    elif (( unread == 0 )); then
        note "no DISCONN events in last ${WINDOW_MIN}m"
    fi
}

lustre_histories() {
    awk -v cutoff="$CUTOFF_EPOCH" '
        function unread(why) {
            if (!(tgt in reason)) { reason[tgt] = why; order[++unreads] = tgt }
            skip = 1
        }
        function finish() {
            if (tgt != "" && !skip && !listed) unread("lctl cut it short before its state_history line")
        }
        /^osc\./ {
            finish()
            tgt = $0; sub(/^osc\./, "", tgt); sub(/\.state=.*$/, "", tgt)
            current = 0; listed = 0; skip = 0
            if ($0 !~ /^osc\.[^ \t]+\.state=$/ || tgt == "") {
                if (tgt == "") tgt = "-"
                unread("lctl named it on a line that is not osc.TARGET.state=")
            }
            next
        }
        !NF { next }
        tgt == "" { tgt = "-"; unread("lctl printed a line before the first target"); next }
        skip { next }
        !current {
            if ($0 ~ /^current_state: [A-Z<>_]+$/) current = 1
            else unread("lctl printed a line where its current_state line belongs")
            next
        }
        !listed {
            if ($0 == "state_history:") listed = 1
            else unread("lctl printed a line where its state_history line belongs")
            next
        }
        /^ - \[ [0-9]+, [A-Z<>_]+ \]$/ {
            gsub(/[][,]/, " ")
            if ($3 == "DISCONN" && $2 + 0 >= cutoff) n[tgt]++
            next
        }
        /^ - \[ [^,]*, [A-Z<>_]+ \]$/ { unread("an event time is not a whole number of seconds"); next }
        { unread("a line of its history is not an event of the form - [ SECONDS, STATE ]") }
        END {
            finish()
            for (t in n) print "DISCONN\t" n[t] "\t" t
            for (i = 1; i <= unreads; i++) print "UNREAD\t" order[i] "\t" reason[order[i]]
        }'
}

lustre_capacity() {
    local mnt=$1 dfout full ifull summ lvl tgt pct
    if query "the capacity of $mnt" lfs df "$mnt"; then
        dfout=$QUERIED
        if grep -q '_UUID' <<<"$dfout"; then
            full=$(lustre_use "$CAP_WARN" <<<"$dfout")
            if [[ -n "$full" ]]; then
                while IFS=$'\t' read -r lvl tgt pct; do
                    case "$lvl" in
                        CRIT) crit "$tgt ${pct}% full (bytes)" ;;
                        WARN) warn "$tgt ${pct}% full (bytes)" ;;
                        *)    crit "the capacity of $tgt on $mnt could not be read: lfs df gave no usable answer for it" ;;
                    esac
                done <<<"$full"
            fi
            summ=$(awk '/filesystem_summary/{print $5}' <<<"$dfout")
            [[ -n "$summ" ]] && info "filesystem $summ used overall"
        else
            crit "lfs df listed no Lustre target of $mnt"
        fi
    fi
    query "the inode use of $mnt" lfs df -i "$mnt" || return 0
    if ! grep -q '_UUID' <<<"$QUERIED"; then
        crit "lfs df -i listed no Lustre target of $mnt"
        return 0
    fi
    ifull=$(lustre_use "$CAP_CRIT" <<<"$QUERIED")
    if [[ -n "$ifull" ]]; then
        while IFS=$'\t' read -r lvl tgt pct; do
            case "$lvl" in
                CRIT) crit "$tgt ${pct}% full (inodes)" ;;
                *)    crit "the inode use of $tgt on $mnt could not be read: lfs df -i gave no usable answer for it" ;;
            esac
        done <<<"$ifull"
    fi
    return 0
}

lustre_use() {
    awk -v w="$1" -v c="$CAP_CRIT" '
        /_UUID/ { pct=$5
                  if ($2 !~ /^[0-9]+$/ || $3 !~ /^[0-9]+$/ || $4 !~ /^[0-9]+$/ || pct !~ /^[0-9]+%$/) {
                      print "UNREAD\t" $1; next }
                  sub(/%/,"",pct)
                  if (pct+0 >= c) print "CRIT\t" $1 "\t" pct
                  else if (pct+0 >= w) print "WARN\t" $1 "\t" pct }'
}

nfs_report() {
    local mnt=$1 src=$2 kind=${3:-NFS} label
    case "$kind" in
        VAST) label="VAST" ;;
        HOME) label="HOME" ;;
        *)    label="NFS"  ;;
    esac
    head2 "$label $mnt  (${src%%:*})"
    mine_note "$mnt"
    [[ "$kind" == HOME ]] && info "your home: $HOME"
    report_latency "$mnt"

    local stats
    stats=$(awk -v m="$mnt" '
        $0 ~ "^device .* mounted on " m " with fstype" { f=1; next }
        f && /^device /  { exit }
        f && /^\tage:/   { age=$2 }
        f && /^\txprt:/  { conn+=$5; sends+=$8; recvs+=$9; badx+=$10; n++ }
        END { if (n) print n, conn, sends, recvs, badx, age+0 }' /proc/self/mountstats)

    if [[ -z "$stats" ]]; then
        info "no mountstats transport data"
    else
        read -r nxprt conn sends recvs badx age <<<"$stats"
        local outstanding=$(( sends - recvs ))
        local reconnects=$(( conn - nxprt ))
        local days=$(( age / 86400 )); (( days < 1 )) && days=1
        info "$nxprt transports (nconnect, shared per server), $(printf "%'d" "$sends") RPCs sent over ${days}d"
        local per_day=$(( reconnects / days ))
        if (( per_day >= 10 )); then
            crit "$reconnects TCP reconnects (~${per_day}/day) - server instability"
        elif (( per_day >= 1 )); then
            warn "$reconnects TCP reconnects (~${per_day}/day)"
        else
            note "$reconnects TCP reconnects in ${days}d - nominal"
        fi
        if (( sends > 0 )); then
            local ppm=$(( badx * 1000000 / sends ))
            (( ppm > 100 )) && warn "bad transaction IDs: $badx (${ppm} ppm)" \
                            || note "bad xids negligible ($badx)"
        fi
        (( outstanding > 5000 )) && warn "$outstanding RPCs outstanding (sends-recvs)"
    fi

    capacity_report "$mnt" "$kind"

    dmesg_scan "nfs" "${src%%:*}"
}

capacity_report() {
    local mnt=$1 kind=${2:-} use="" iuse="" sz=""
    query "the capacity of $mnt" df -BG --output=pcent,size,ipcent "$mnt" || return 0
    read -r use sz iuse < <(awk 'NR==2 && NF==3 { gsub(/%/,""); print $1, $2, $3 }' <<<"$QUERIED")
    if ! [[ "$use" =~ ^[0-9]+$ && "$sz" =~ ^[0-9]+G$ && "$iuse" =~ ^([0-9]+|-)$ ]]; then
        crit "the capacity of $mnt could not be read: df gave no usable answer"
        return 0
    fi
    if [[ "$kind" == HOME ]]; then
        info "export ${use}% full of ${sz}: the whole export, which may be shared, not your quota"
        info "for your own usage: du -sh \$HOME  (slow) or your site's quota tool"
        (( use >= CAP_CRIT )) && crit "home export ${use}% full - writes may fail for every home on it"
    else
        (( use >= CAP_CRIT )) && crit "$mnt ${use}% full" \
        || { (( use >= CAP_WARN )) && warn "$mnt ${use}% full" || info "$mnt ${use}% full"; }
    fi
    if [[ "$iuse" != "-" ]]; then
        (( iuse >= CAP_CRIT )) && crit "$mnt ${iuse}% of inodes used" \
        || { (( iuse >= CAP_WARN )) && warn "$mnt ${iuse}% of inodes used" \
             || info "$mnt ${iuse}% of inodes used"; }
    fi
}

other_report() {
    local mnt=$1 src=$2 kind=$3 fstype=$4 tag stem needle
    head2 "$kind $mnt  ($fstype, $src)"
    mine_note "$mnt"
    report_latency "$mnt"
    capacity_report "$mnt" "$kind"

    tag=${fstype#fuse.}
    stem=${tag%fs}
    [[ ${#stem} -ge 5 ]] && tag="$tag|$stem"
    tag="${tag^^}|${tag}"
    if [[ "$kind" == LOCAL ]]; then
        needle=$(readlink -f "$src" 2>/dev/null)
        needle=${needle##*/}
    else
        needle=${src#//}; needle=${needle%%:*}; needle=${needle%%/*}
        [[ "$needle" =~ ^[0-9.]+$ ]] || needle=${needle%%.*}
    fi
    if [[ -z "$needle" ]]; then
        info "no device name to match against the kernel log"
    else
        dmesg_scan "$tag" "$needle"
    fi
}

run dmesg; DMESG_RC=$?; DMESG_BUF=$BOUNDED

dmesg_scan() {
    local tag=$1 needle=$2 hits
    if (( DMESG_RC != 0 )) || [[ -z "$DMESG_BUF" ]]; then
        info "kernel log unreadable (dmesg_restrict)"
        return
    fi
    hits=$(awk -v cut="$CUTOFF_UPTIME" -v tag="$tag" -v nd="$needle" '
        match($0, /^\[[ ]*[0-9]+\./) {
            ts = substr($0, 2, RLENGTH-2) + 0
            if (ts < cut) next
            if ($0 !~ tag || $0 !~ nd) next
            if ($0 ~ /not responding|timed out|was lost|evicted|Connection restored|error/) n++
        } END { print n+0 }' <<<"$DMESG_BUF")
    if (( hits > 0 )); then
        warn "$hits kernel messages about this filesystem in last ${WINDOW_MIN}m (dmesg | grep -i $needle)"
    else
        note "no kernel errors in last ${WINDOW_MIN}m"
    fi
}

declare -A SYSCALL_NAME=([0]=read [1]=write [2]=open [3]=close [4]=stat [5]=fstat
                         [6]=lstat [16]=ioctl [21]=access [22]=pipe [74]=fsync
                         [77]=ftruncate [78]=getdents [82]=rename [83]=mkdir
                         [84]=rmdir [87]=unlink [88]=symlink [89]=readlink
                         [72]=fcntl [137]=statfs [138]=fstatfs [188]=setxattr
                         [191]=getxattr [217]=getdents64 [257]=openat
                         [262]=newfstatat [263]=unlinkat [285]=fallocate
                         [316]=renameat2)
[[ "$(uname -m)" == x86_64 ]] || SYSCALL_NAME=()

stuck_procs() {
    head2 "WEDGED PROCESSES"
    local found=0 pid st line owner target basis cwd sysno sysname cmd
    for d in /proc/[0-9]*; do
        pid=${d#/proc/}
        { line=$(<"$d/stat"); } 2>/dev/null || continue
        [[ -n "$line" ]] || continue
        st=${line#*') '}; st=${st%% *}
        [[ "$st" == D || "$st" == I ]] || continue
        bounded 3 tr '\0' ' ' <"$d/cmdline" 2>/dev/null
        case "$?" in
            0) cmd=$BOUNDED ;;
            124|137) cmd="(no command line within 3s)" ;;
            *) continue ;;
        esac
        [[ -n "${cmd// /}" ]] || continue
        owner=$(stat -c '%U' "$d" 2>/dev/null)
        (( ALL_USERS )) || [[ "$owner" == "$PROC_USER" ]] || continue

        target=""; basis=""
        bounded 3 ls -l "$d/fd"
        while read -r l; do
            for m in "${ALL_MNT[@]}"; do
                [[ "$l" == "$m"/* ]] && { target="$m"; basis="open fd"; break 2; }
            done
        done < <(awk '{print $NF}' <<<"$BOUNDED")
        if [[ -z "$target" ]]; then
            for m in "${ALL_MNT[@]}"; do
                [[ "$cmd" == *"$m"* ]] && { target="$m"; basis="argument"; break; }
            done
        fi
        if [[ -z "$target" ]]; then
            bounded 3 readlink "$d/cwd"; cwd=$BOUNDED
            for m in "${ALL_MNT[@]}"; do
                [[ "$cwd" == "$m"/* || "$cwd" == "$m" ]] && { target="$m"; basis="cwd"; break; }
            done
        fi
        [[ -z "$target" ]] && continue

        bounded 2 awk '{print $1}' "$d/syscall"; sysno=$BOUNDED
        sysname=${SYSCALL_NAME[${sysno:-x}]:-syscall_${sysno:-?}}
        local etime
        bounded 3 ps -o etime= -p "$pid"; etime=${BOUNDED// /}
        cmd=${cmd:0:58}
        crit "pid $pid [$st] blocked ${etime} in ${sysname}() on ${target} (via ${basis})"
        printf '           %s%s (%s)%s\n' "$D" "$cmd" "$owner" "$N"
        found=1
    done
    (( found )) || note "no processes blocked in uninterruptible sleep"
    (( found )) && printf '           %sthese ignore SIGKILL until the backend recovers%s\n' "$D" "$N"
}

printf '%sFilesystem health  -  %s  -  %s  -  window %sm%s\n' \
    "$B" "$(hostname -s)" "$(date '+%Y-%m-%d %H:%M:%S')" "$WINDOW_MIN" "$N"
(( ALL_FS )) && printf '%sscope: all mounted filesystems (--all)%s\n' "$D" "$N"
(( MINE ))   && printf '%sscope: storage of %s (--mine) - %d other mount(s) skipped%s\n' \
                       "$D" "$PROC_USER" "$SKIPPED_NOT_MINE" "$N"

if [[ ${#LUSTRE_MNT[@]} -eq 0 && ${#NFS_MNT[@]} -eq 0 && ${#OTHER_MNT[@]} -eq 0 ]]; then
    head2 "SUMMARY"
    printf '  %sno filesystems matched%s%s\n' "$Y" "$N" \
           "$([[ -n "$ONLY_FS" ]] && echo " - nothing mounted at: $ONLY_FS")"
    (( MINE )) && printf '  %sno group storage found for %s; try --all%s\n' \
                         "$D" "$PROC_USER" "$N"
    exit 1
fi

for m in "${LUSTRE_MNT[@]}"; do lustre_report "$m"; done
for i in "${!NFS_MNT[@]}"; do nfs_report "${NFS_MNT[$i]}" "${NFS_SRC[$i]}" "${NFS_KIND[$i]}"; done
for i in "${!OTHER_MNT[@]}"; do
    other_report "${OTHER_MNT[$i]}" "${OTHER_SRC[$i]}" "${OTHER_KIND[$i]}" "${OTHER_TYPE[$i]}"
done
if (( ${#UNCHECKED[@]} )); then
    head2 "NOT CHECKED"
    for want in "${UNCHECKED[@]}"; do crit "nothing is mounted at $want, so it was not checked"; done
fi
(( SHOW_PROCS )) && stuck_procs

head2 "SUMMARY"
case "$WORST" in
    0) printf '  %sHEALTHY%s  - checked %d lustre, %d nfs/vast, %d other%s\n' "$G" "$N" \
              "${#LUSTRE_MNT[@]}" "${#NFS_MNT[@]}" "${#OTHER_MNT[@]}" \
              "$( (( HOME_CHECKED )) && echo ' (home included)')" ;;
    1) printf '  %sDEGRADED%s - warnings above; usable but watch it\n' "$Y" "$N" ;;
    2) printf '  %sUNHEALTHY%s - critical findings above.\n' "$R" "$N"
       printf '  %sIf jobs are wedged, report to %s with the affected\n' "$D" \
              "${SGPU_SUPPORT_CONTACT:-your storage administrators}"
       printf '  server and the CRIT lines from this report.%s\n' "$N" ;;
esac
exit "$WORST"
