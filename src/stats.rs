#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Stat {
    // negamax nodes (depth > 0, past the qsearch drop)
    Nodes,
    Draw,
    MateDistance,
    Cuckoo,
    TtCut,
    TbCut,
    RazorTry,
    RazorCut,
    RfpCut,
    NmpTry,
    NmpCut,
    ProbcutTry,
    ProbcutCut,
    TtProbcutCut,
    MulticutCut,
    // negamax move loop (non-root, excluded move not counted)
    Moves,
    SeePrune,
    HistoryPrune,
    LmpPrune,
    LmpSkipped,
    FutilityPrune,
    FutilitySkipped,
    CaptureFutilityPrune,
    MovesSearched,
    // qsearch
    QNodes,
    QTtCut,
    QStandPat,
    QMoves,
    QSeePrune,
    Count,
}

const N: usize = Stat::Count as usize;

const NAMES: [&str; N] = [
    "nodes",
    "draw",
    "mate_distance",
    "cuckoo",
    "tt_cut",
    "tb_cut",
    "razor_try",
    "razor_cut",
    "rfp_cut",
    "nmp_try",
    "nmp_cut",
    "probcut_try",
    "probcut_cut",
    "tt_probcut_cut",
    "multicut_cut",
    "moves",
    "see_prune",
    "history_prune",
    "lmp_prune",
    "lmp_skipped",
    "futility_prune",
    "futility_skipped",
    "capture_futility_prune",
    "moves_searched",
    "q_nodes",
    "q_tt_cut",
    "q_stand_pat",
    "q_moves",
    "q_see_prune",
];

#[cfg(feature = "stats")]
mod imp {
    use super::N;
    use std::sync::atomic::AtomicU64;
    pub static C: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
}

#[inline(always)]
pub fn add(_s: Stat, _n: u64) {
    #[cfg(feature = "stats")]
    imp::C[_s as usize].fetch_add(_n, std::sync::atomic::Ordering::Relaxed);
}

#[inline(always)]
pub fn inc(s: Stat) {
    add(s, 1);
}

pub fn enabled() -> bool {
    cfg!(feature = "stats")
}

pub fn dump() {
    #[cfg(feature = "stats")]
    for (i, name) in NAMES.iter().enumerate() {
        println!(
            "stat {} {}",
            name,
            imp::C[i].load(std::sync::atomic::Ordering::Relaxed)
        );
    }
    #[cfg(not(feature = "stats"))]
    {
        let _ = NAMES;
        println!("info string stats disabled, build with --features stats");
    }
}

pub fn reset() {
    #[cfg(feature = "stats")]
    for c in imp::C.iter() {
        c.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}
