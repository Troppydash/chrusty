use crate::stats::{self, Stat};
use std::{
    os::linux::raw::stat,
    sync::{Arc, RwLock, atomic::Ordering},
};

use cozy_chess::{Board, Move, Piece};

use crate::{
    cuckoo,
    ext::{ColoredPiece, ExtBoard, ExtMove, MoveList},
    helpers::{avg, lerp},
    heuristic::Heuristic,
    movepick::{Movepick, Stage},
    nnue::{NNUE, network::Permute},
    param::*,
    rep::is_rep,
    see::{self, piece_value, see_ge},
    spsa::Parameters,
    stack::{KeyStack, PawnKey, PvList, SearchStack},
    tb::TableBase,
    timer::Timer,
    tt::{FLAG_ALPHA, FLAG_BETA, FLAG_EXACT, FLAG_NONE, TablePtr, get_50mr_key, get_can_use},
};

// pyrrhic-rs 0.2.0 overstates loaded cardinality, hack to 5
const TABLEBASE_PIECE_LIMIT: u32 = 5;

fn can_probe_tablebase(pos: &Board, root: bool) -> bool {
    pos.occupied().len() <= TABLEBASE_PIECE_LIMIT
        && if root {
            TableBase::static_test_root(pos)
        } else {
            TableBase::static_test(pos)
        }
}

const NORMALIZE_TO_PAWN_VALUE: i32 = 285;

fn to_uci_cp(score: i16) -> i32 {
    if score.abs() <= VALUE_EVAL {
        score as i32 * 100 / NORMALIZE_TO_PAWN_VALUE
    } else {
        score as i32
    }
}

fn format_uci_score(score: i16) -> String {
    if score > VALUE_CHECKMATE {
        let ply = VALUE_INF - score;
        format!("mate {}", ply / 2 + ply % 2)
    } else if score < -VALUE_CHECKMATE {
        let ply = -VALUE_INF - score;
        format!("mate {}", ply / 2 + ply % 2)
    } else {
        format!("cp {}", to_uci_cp(score))
    }
}

#[derive(Clone, Debug)]
pub struct RootMove {
    pv_list: PvList,
    average_score: i16,
    score: i16,
    nodes: i64,
}

impl RootMove {
    fn new(m: &Move) -> Self {
        let mut pv_list = PvList::new();
        pv_list.set(m, &PvList::new());
        Self {
            pv_list,
            average_score: VALUE_NONE,
            score: 0,
            nodes: 0,
        }
    }
}

pub struct SearchResult {
    pub root: RootMove,
    pub depth: i8,
}

pub struct Engine {
    stack: Box<[SearchStack]>,
    key_stack: KeyStack,
    pawn_key: PawnKey,
    // need to Box for movepick ptr
    heuristic: Box<Heuristic>,
    nodes: i64,
    prev_score: Option<i16>,
    tb_hits: i64,
    startpos: Board,
    root_depth: i8,
    root_delta: i32,
    root_moves: Box<[RootMove]>,
    timer: Arc<Timer>,
    table: TablePtr,
    nnue: NNUE,
    settings: Parameters,
    tb: Option<TableBase>,
}

impl Engine {
    pub fn new(timer: Arc<Timer>, table: TablePtr) -> Self {
        Self {
            stack: vec![SearchStack::new(); SS_SIZE].into_boxed_slice(),
            key_stack: KeyStack::new(),
            pawn_key: PawnKey::new(),
            heuristic: Box::new(Heuristic::new()),
            nodes: 0,
            prev_score: None,
            tb_hits: 0,
            startpos: Board::startpos(),
            root_depth: 0,
            root_delta: 1,
            root_moves: vec![].into_boxed_slice(),
            timer,
            table,
            nnue: NNUE::build(&Permute::load()),
            settings: Parameters::default(),
            tb: None,
        }
    }

    pub fn set_settings(&mut self, settings: &Parameters) {
        self.settings = settings.clone();
        self.heuristic.set_settings(settings);
    }

    pub fn set_tb(&mut self, tb: Option<TableBase>) {
        self.tb = tb;
    }

    pub fn newgame(&mut self) {
        self.heuristic.clear();
        self.nnue.clear();
        self.prev_score = None;
    }

    fn sort_root_moves(&mut self) {
        let mut best = 0;
        for i in 1..self.root_moves.len() {
            if self.root_moves[i].score > self.root_moves[best].score {
                best = i;
            }
        }

        self.root_moves.swap(0, best);
    }

    fn make_move(&mut self, pos: &Board, m: Move, key: u64, ss: usize) -> Board {
        self.stack[ss].m = m.clone();
        self.key_stack.push(key);
        self.pawn_key.push(pos, m);
        self.stack[ss].cont_hist = self.heuristic.get_cont_hist_index(pos, m);
        self.stack[ss].key = key;

        let mut new_pos = pos.clone();
        if m.is_null() {
            self.stack[ss].piece = None;
            self.stack[ss].cont_corrhist = (12, 0);
            self.nnue.make_null_move();

            new_pos.null_move().unwrap()
        } else {
            self.stack[ss].piece = Some(pos.color_piece_on(m.from).unwrap());
            self.stack[ss].cont_corrhist = self.heuristic.get_cont_corrhist_index(pos, m);

            new_pos.play_unchecked(m);
            self.nnue.make_move(pos, &new_pos, m);

            new_pos
        }
    }

    #[inline(always)]
    fn prefetch(&self, pos: &Board, m: Move) {
        let halfmove_clock = (pos.halfmove_clock() as usize + 1).min(100);
        let child_key = pos.new_hash(m) ^ get_50mr_key(halfmove_clock);
        self.table.get().prefetch(child_key);
    }

    fn unmake_move(&mut self, pos: &Board, key: u64, ss: usize) {
        if !self.stack[ss].m.is_null() {
            self.nnue.unmake_move();
        } else {
            self.nnue.unmake_null_move();
        }
        self.key_stack.pop();
        self.pawn_key.pop();
    }

    fn evaluate(&mut self, pos: &Board) -> i16 {
        let stage = (10 * pos.pieces(Piece::Queen).len()
            + 5 * pos.pieces(Piece::Rook).len()
            + 3 * pos.pieces(Piece::Bishop).len()
            + 3 * pos.pieces(Piece::Knight).len()
            + 2 * pos.pieces(Piece::Pawn).len()) as i32;

        let c = if let Some(prev_score) = self.prev_score {
            let prev_score = prev_score as i32;
            (CONTEMPT as i32 + 88 * prev_score / (prev_score.abs() + 200)) * stage / 100
        } else {
            CONTEMPT as i32 * stage / 100
        };
        let contempt = if pos.side_to_move() == self.startpos.side_to_move() {
            c
        } else {
            -c
        };

        let mut score = self.nnue.evaluate(pos);
        score += contempt;
        score -= score * pos.halfmove_clock() as i32 / 300;

        return score.clamp(-VALUE_EVAL as i32, VALUE_EVAL as i32) as i16;
    }

    #[inline]
    fn check_limits(&self) -> bool {
        // Both searches must poll: qsearch also advances the shared node counter.
        if self.nodes % 4096 == 0 {
            self.timer.check();
            if self.nodes >= self.timer.max_nodes.load(Ordering::Relaxed) {
                self.timer.force_stop();
            }

            return self.timer.stopped();
        }
        false
    }

    fn qsearch(
        &mut self,
        pos: &Board,
        mut alpha: i16,
        mut beta: i16,
        depth: i8,
        ss: usize,
        is_pv: bool,
    ) -> i16 {
        self.nodes += 1;
        stats::inc(Stat::QNodes);

        if self.check_limits() {
            return 0;
        }

        let ply = self.stack[ss].ply;
        self.stack[ss].pv_list.clear();

        assert!(alpha < beta, "alpha beta invariance {} {}", alpha, beta);

        //- prevent high depths
        if ply > MAX_DEPTH - 4 || depth < MIN_QDEPTH {
            if pos.in_check() {
                return VALUE_DRAW;
            }

            let score = self.evaluate(pos);
            return self.static_correction(pos, score, ss);
        }

        if pos.has_insufficient_material() {
            return VALUE_DRAW;
        }

        if pos.halfmove_clock() >= 100 {
            if pos.in_check() && !pos.any_moves() {
                return lose_in(ply);
            }

            return VALUE_DRAW;
        }

        if is_rep(pos, ply as usize, &self.key_stack) {
            return VALUE_DRAW;
        }

        // mate score pruning
        alpha = alpha.max(lose_in(ply));
        beta = beta.min(win_in(ply + 1));
        if alpha >= beta {
            return alpha;
        }

        if alpha < VALUE_DRAW && cuckoo::is_upcoming_rep(pos, &self.key_stack, ply) {
            alpha = VALUE_DRAW;
            if alpha >= beta {
                return alpha;
            }
        }

        //- tt
        // this clone only clones the tt ptr
        let key = pos.correct_hash();
        let tt_key = key ^ get_50mr_key(pos.halfmove_clock() as usize);
        let table = self.table.clone();
        let table = table.get();
        let tt_age = table.get_age();
        let (reader, writer) = table.get(tt_key);
        let mut tt_data = reader.get(tt_key, ply, depth, alpha, beta);

        //- tt parsing
        tt_data.pv = if tt_data.hit && !tt_data.pv.is_null() && pos.is_legal(tt_data.pv) {
            tt_data.pv
        } else {
            Move::NULL_MOVE
        };

        //- tt cutoff
        if !is_pv && tt_data.can_use {
            stats::inc(Stat::QTtCut);
            return tt_data.score;
        }

        //- adjusted/unadjusted evals
        let mut unadjusted_static = VALUE_NONE;
        let mut best_score = -VALUE_INF;
        let mut futility_base = -VALUE_INF;
        let in_check = pos.in_check();
        self.stack[ss].conseq_checks = 0;
        if in_check {
            self.stack[ss].conseq_checks = self.stack[ss - 2].conseq_checks + 1;
        } else {
            if tt_data.hit {
                unadjusted_static = tt_data.static_score;
                if !is_valid(unadjusted_static) {
                    unadjusted_static = self.evaluate(pos);
                }
                best_score = self.static_correction(pos, unadjusted_static, ss);

                //- use tt score to improve static score
                let can_improve_static =
                    get_can_use(tt_data.score, tt_data.flag, best_score, best_score);
                if is_valid(tt_data.score) && !is_decisive(tt_data.score) && can_improve_static {
                    best_score = tt_data.score;
                }
            } else {
                unadjusted_static = self.evaluate(pos);
                best_score = self.static_correction(pos, unadjusted_static, ss);

                unsafe { &mut *writer }.set(
                    tt_key,
                    Move::NULL_MOVE,
                    ply,
                    UNSEARCH_DEPTH,
                    FLAG_NONE,
                    VALUE_NONE,
                    unadjusted_static,
                    false,
                    tt_age,
                );
            }

            //- standing pat
            if best_score >= beta {
                stats::inc(Stat::QStandPat);
                if !is_decisive(best_score) && !is_decisive(beta) {
                    return lerp(best_score, beta, 0.8);
                }

                return best_score;
            }

            if best_score > alpha {
                alpha = best_score;
            }
        }

        //- negamax
        let mut move_count = 0;
        let mut best_move = Move::NULL_MOVE;
        let mut movepick = Movepick::new_qsearch(
            pos.clone(),
            tt_data.pv,
            ply,
            depth,
            is_pv,
            &self.stack,
            ss,
            self.pawn_key.get(),
            &self.heuristic,
            in_check,
            Some(&mut self.nnue),
        );
        loop {
            let next_move = movepick.next_move();
            if next_move.is_null() {
                break;
            }

            move_count += 1;
            stats::inc(Stat::QMoves);

            if !is_loss(best_score) {
                //- see pruning
                if !in_check
                    && !see::see_ge(
                        pos,
                        next_move.inner,
                        -self.settings.p_qsee_margin - (depth as i32 * 30) as i32,
                        &self.settings,
                    )
                {
                    stats::inc(Stat::QSeePrune);
                    continue;
                }
            }

            self.prefetch(pos, next_move.inner);
            let new_pos = self.make_move(pos, next_move.inner, key, ss);
            let score = -self.qsearch(&new_pos, -beta, -alpha, depth - 1, ss + 1, is_pv);
            self.unmake_move(pos, key, ss);

            if self.timer.stopped() {
                return 0;
            }

            if score > best_score {
                best_score = score;

                if score > alpha {
                    best_move = next_move.inner;

                    if score >= beta {
                        break;
                    }

                    alpha = score;
                }
            }
        }

        //- mates
        if in_check && move_count == 0 {
            return lose_in(ply);
        } else if !in_check && move_count == 0 && !pos.any_moves() {
            return VALUE_DRAW;
        } else {
            if !is_decisive(best_score) && !is_decisive(beta) && best_score > beta {
                best_score = lerp(best_score, beta, 0.5);
            }

            if best_score >= beta && !best_move.is_null() {
                let bonus = (self.settings.p_qhistory_bonus
                    - self.settings.p_qhistory_check * in_check as i32)
                    as i16;
                self.heuristic
                    .weak_update_history(pos, best_move, &self.stack, ss, bonus);
            }
        }

        let flag = if best_score >= beta {
            FLAG_BETA
        } else {
            FLAG_ALPHA
        };

        unsafe { &mut *writer }.set(
            tt_key,
            best_move,
            ply,
            depth.max(-5),
            flag,
            best_score,
            unadjusted_static,
            is_pv || (tt_data.hit && tt_data.is_pv),
            tt_age,
        );

        best_score
    }

    fn negamax(
        &mut self,
        pos: &Board,
        mut alpha: i16,
        mut beta: i16,
        mut depth: i8,
        ss: usize,
        is_pv: bool,
        cut_node: bool,
    ) -> i16 {
        depth = depth.min(MAX_DEPTH);
        self.nodes += 1;

        let ply = self.stack[ss].ply;
        let is_root = ply == 0;

        assert!(alpha < beta, "alpha beta invariance {} {}", alpha, beta);
        assert!(!(is_root && cut_node));
        assert!(!(is_pv && cut_node));

        self.stack[ss].pv_list.clear();
        self.stack[ss].move_count = 0;

        if self.check_limits() {
            return 0;
        }

        //- prevent high depths
        if ply > MAX_DEPTH - 4 {
            if pos.in_check() {
                return VALUE_DRAW;
            }

            let score = self.evaluate(pos);
            return self.static_correction(pos, score, ss);
        }

        //- qsearch drop
        if depth <= 0 {
            self.nodes -= 1;
            return self.qsearch(pos, alpha, beta, 0, ss, is_pv);
        }
        stats::inc(Stat::Nodes);

        self.stack[ss + 2].cutoff_count = 0;
        let key = pos.correct_hash();
        let tt_key = key ^ get_50mr_key(pos.halfmove_clock() as usize);

        //- simple draw checks
        if !is_root {
            if pos.has_insufficient_material() {
                stats::inc(Stat::Draw);
                return VALUE_DRAW;
            }

            if pos.halfmove_clock() >= 100 {
                stats::inc(Stat::Draw);
                if pos.in_check() && !pos.any_moves() {
                    return lose_in(ply);
                }

                return VALUE_DRAW;
            }

            if is_rep(pos, ply as usize, &self.key_stack) {
                stats::inc(Stat::Draw);
                return VALUE_DRAW;
            }

            //- mate score pruning
            alpha = alpha.max(lose_in(ply));
            beta = beta.min(win_in(ply + 1));
            if alpha >= beta {
                stats::inc(Stat::MateDistance);
                return alpha;
            }

            //- cuckoo
            if alpha < VALUE_DRAW && cuckoo::is_upcoming_rep(pos, &self.key_stack, ply) {
                alpha = VALUE_DRAW;
                if alpha >= beta {
                    stats::inc(Stat::Cuckoo);
                    return alpha;
                }
            }
        }

        //- tt
        // this clone only clones the tt ptr
        let table = self.table.clone();
        let table = table.get();
        let tt_age = table.get_age();
        let (reader, writer) = table.get(tt_key);
        let mut tt_data = reader.get(tt_key, ply, depth, alpha, beta);

        //- tt parsing
        let excluded = self.stack[ss].excluded;
        let has_excluded = !excluded.is_null();

        self.stack[ss].tt_pv = if has_excluded {
            self.stack[ss].tt_pv
        } else {
            is_pv || (tt_data.hit && tt_data.is_pv)
        };

        // legality
        tt_data.pv =
            if !has_excluded && tt_data.hit && !tt_data.pv.is_null() && pos.is_legal(tt_data.pv) {
                tt_data.pv
            } else {
                Move::NULL_MOVE
            };

        //- always use pv of root_moves for later search
        if is_root && depth > 1 {
            tt_data.pv = self.root_moves[0].pv_list.pv();
        }

        let is_tt_capture = if tt_data.pv.is_null() {
            false
        } else {
            !pos.is_quiet(tt_data.pv)
        };

        //- tt early return
        if !is_pv
            && !has_excluded
            && tt_data.can_use
            && ((cut_node == (tt_data.score >= beta)) || depth > 5)
            && tt_data.depth >= depth + (tt_data.score >= beta) as i8
        {
            if pos.halfmove_clock() < 90 {
                if !tt_data.pv.is_null() && tt_data.score >= beta {
                    self.heuristic.update_tt_history(
                        pos,
                        tt_data.pv,
                        depth,
                        ply,
                        &self.stack,
                        self.pawn_key.get(),
                        ss,
                    );
                }

                stats::inc(Stat::TtCut);
                return tt_data.score;
            }
        }

        //- adjusted/unadjusted evals
        let mut unadjusted_static = VALUE_NONE;
        let mut tt_static = VALUE_NONE;
        let in_check = pos.in_check();
        let mut complexity = 0;
        self.stack[ss].conseq_checks = 0;
        if in_check {
            self.stack[ss].conseq_checks = self.stack[ss - 2].conseq_checks + 1;
            self.stack[ss].adjusted_static = VALUE_NONE;
        } else if has_excluded {
            unadjusted_static = self.stack[ss].adjusted_static;
            tt_static = self.stack[ss].adjusted_static;
            self.nnue.catchup(pos);

            if tt_data.hit && is_valid(tt_data.score) {
                //- use tt score to improve static score
                let can_improve_static = get_can_use(
                    tt_data.score,
                    tt_data.flag,
                    self.stack[ss].adjusted_static,
                    self.stack[ss].adjusted_static,
                );
                if !is_decisive(tt_data.score) && can_improve_static {
                    tt_static = tt_data.score;
                }
            }
        } else if tt_data.hit {
            unadjusted_static = tt_data.static_score;
            if !is_valid(unadjusted_static) {
                unadjusted_static = self.evaluate(pos);
            } else if is_pv {
                self.nnue.catchup(pos);
            }
            self.stack[ss].adjusted_static = self.static_correction(pos, unadjusted_static, ss);
            tt_static = self.stack[ss].adjusted_static;
            complexity = (unadjusted_static as i32 - self.stack[ss].adjusted_static as i32).abs();

            if tt_data.hit && is_valid(tt_data.score) {
                //- use tt score to improve static score
                let can_improve_static = get_can_use(
                    tt_data.score,
                    tt_data.flag,
                    self.stack[ss].adjusted_static,
                    self.stack[ss].adjusted_static,
                );
                if !is_decisive(tt_data.score) && can_improve_static {
                    tt_static = tt_data.score;
                }
            }
        } else {
            unadjusted_static = self.evaluate(pos);
            self.stack[ss].adjusted_static = self.static_correction(pos, unadjusted_static, ss);
            tt_static = self.stack[ss].adjusted_static;
            complexity = (unadjusted_static as i32 - self.stack[ss].adjusted_static as i32).abs();

            unsafe { &mut *writer }.set(
                tt_key,
                Move::NULL_MOVE,
                ply,
                UNSEARCH_DEPTH,
                FLAG_NONE,
                VALUE_NONE,
                unadjusted_static,
                self.stack[ss].tt_pv,
                tt_age,
            );
        }

        let static_complexity = (tt_static as i32 - self.stack[ss].adjusted_static as i32).abs();

        //- syzygy
        let mut max_score = VALUE_INF;
        let mut best_score = -VALUE_INF;
        if !has_excluded
            && !is_root
            && can_probe_tablebase(pos, false)
            && let Some(tb) = &self.tb
            && tb.test(pos)
            && let Some(wdl) = tb.query(pos)
        {
            self.tb_hits += 1;
            let tb_score = VALUE_SYZYGY - ply as i16;
            let (score, flag) = if wdl < -1 {
                (-tb_score, FLAG_ALPHA)
            } else if wdl > 1 {
                (tb_score, FLAG_BETA)
            } else {
                (VALUE_DRAW, FLAG_EXACT)
            };

            if get_can_use(score, flag, alpha, beta) {
                unsafe { &mut *writer }.set(
                    tt_key,
                    Move::NULL_MOVE,
                    ply,
                    i16::min(MAX_DEPTH as i16, depth as i16 + 5) as i8,
                    flag,
                    score,
                    VALUE_NONE,
                    self.stack[ss].tt_pv,
                    tt_age,
                );

                stats::inc(Stat::TbCut);
                return score;
            }

            if flag == FLAG_BETA {
                best_score = score;
                alpha = alpha.max(score);
            } else if is_pv && flag == FLAG_ALPHA {
                max_score = score;
            }
        }

        if is_valid(self.stack[ss - 1].adjusted_static) && is_valid(self.stack[ss].adjusted_static)
        {
            let eval_change =
                self.stack[ss].adjusted_static as i32 + self.stack[ss - 1].adjusted_static as i32;
            let reduction = self.stack[ss - 1].reduction;

            if reduction >= 2 && eval_change <= -50 {
                depth += 1;
            }
        }

        // TODO: consider tt_static
        let mut improving = false;
        let mut improvement = 0;
        if in_check {
            improving = false;
            improvement = 0;
        } else if is_valid(self.stack[ss - 2].adjusted_static)
            && is_valid(self.stack[ss].adjusted_static)
        {
            improvement =
                self.stack[ss].adjusted_static as i32 - self.stack[ss - 2].adjusted_static as i32;
            improving = improvement > 0;
        } else if is_valid(self.stack[ss - 4].adjusted_static)
            && is_valid(self.stack[ss].adjusted_static)
        {
            improvement =
                self.stack[ss].adjusted_static as i32 - self.stack[ss - 4].adjusted_static as i32;
            improving = improvement > 0;
        }

        let is_singular = tt_data.hit
            && is_valid(tt_data.score)
            && !is_decisive(tt_data.score)
            && (tt_data.flag == FLAG_EXACT || tt_data.flag == FLAG_BETA)
            && tt_data.depth >= depth - 3
            && depth >= 5;

        if !is_root && !in_check {
            //- razoring
            if !is_pv
                && is_valid(tt_static)
                && alpha < 2000
                && (tt_static as i32)
                    < (alpha as i32 - self.settings.p_razor_margin * depth as i32 * depth as i32)
            {
                stats::inc(Stat::RazorTry);
                let score = self.qsearch(pos, alpha, beta, 0, ss, false);
                if self.timer.stopped() {
                    return 0;
                }
                if score <= alpha {
                    stats::inc(Stat::RazorCut);
                    return score;
                }
            }

            //- static null move pruning
            let margin = {
                let depth = depth as i32;
                self.settings.p_rfp_quad * depth * depth + self.settings.p_rfp_depth * depth
                    - self.settings.p_rfp_improving * improving as i32
                    + complexity / self.settings.p_rfp_complexity_div
            };
            if !is_pv
                && is_valid(tt_static)
                && !is_loss(beta)
                && !is_win(tt_static)
                && !has_excluded
                // && depth <= 16
                && tt_static as i32 >= beta as i32 + margin.max(1)
            {
                stats::inc(Stat::RfpCut);
                return lerp(tt_static, beta, 0.7);
            }

            //- null move pruning
            let material = pos.material(&self.settings);
            if cut_node
                && ply as i32 >= self.stack[0].nmp_min_ply
                && !has_excluded
                && material >= self.settings.p_nmp_material
                && pos.has_non_pawns(pos.side_to_move())
                && !self.stack[ss - 1].m.is_null()
                && is_valid(tt_static)
                && !is_loss(beta)
                && tt_static as i32
                    >= beta as i32
                        + (self.settings.p_nmp_margin
                            - self.settings.p_nmp_margin_depth * depth as i32)
                            .max(1)
                && self.stack[ss].adjusted_static >= beta
            {
                let reduction = (self.settings.p_nmp_base
                    + depth as i32 / self.settings.p_nmp_depth_div)
                    + ((self.stack[ss].adjusted_static as i32 - beta as i32) as i32
                        / self.settings.p_nmp_eval_div)
                        .clamp(0, self.settings.p_nmp_eval_max)
                    + self.settings.p_nmp_improving * improving as i32;

                stats::inc(Stat::NmpTry);
                let reduced_depth = i32::max(0, depth as i32 - reduction) as i8;
                self.prefetch(pos, Move::NULL_MOVE);
                let new_pos = self.make_move(pos, Move::NULL_MOVE, key, ss);
                let score = -self.negamax(
                    &new_pos,
                    -beta,
                    -beta + 1,
                    reduced_depth,
                    ss + 1,
                    false,
                    false,
                );
                self.unmake_move(pos, key, ss);

                if self.timer.stopped() {
                    return 0;
                }

                if score >= beta && !is_win(score) {
                    if self.stack[0].nmp_min_ply > 0 || depth <= 16 {
                        stats::inc(Stat::NmpCut);
                        return score;
                    }

                    // no nmp until [nmp_min_ply + extra], afterwards no verified search on nmp
                    self.stack[0].nmp_min_ply = ply as i32 + 3 * reduced_depth as i32 / 4;
                    let verified =
                        self.negamax(pos, beta - 1, beta, reduced_depth, ss, false, false);
                    self.stack[0].nmp_min_ply = 0;

                    if self.timer.stopped() {
                        return 0;
                    }

                    if verified >= beta {
                        stats::inc(Stat::NmpCut);
                        return verified;
                    }
                }
            }

            //- iir
            if (is_pv || cut_node) && depth >= (2 + 2 * cut_node as i8) && tt_data.pv.is_null() {
                depth -= 1;
            }

            //- probcut
            let probcut_beta = beta as i32 + self.settings.p_probcut_beta;
            if !is_pv
                && depth >= PROBCUT_DEPTH_MIN
                && probcut_beta < VALUE_EVAL as i32
                && !is_decisive(beta)
                && is_valid(tt_static)
                &&
                    // also ignore when tt score is < probcut beta
                 !( tt_data.hit
                    && is_valid(tt_data.score)
                    && ((tt_data.score as i32) < probcut_beta)
                    && (tt_data.depth >= depth - 3))
            {
                stats::inc(Stat::ProbcutTry);
                let mut tt_move = Move::NULL_MOVE;
                let margin = (probcut_beta - tt_static as i32).clamp(-10000, 10000)
                    * self.settings.p_probcut_margin
                    / 1024;

                if is_tt_capture && see_ge(pos, tt_data.pv, margin, &self.settings) {
                    tt_move = tt_data.pv;
                }

                let mut movepick = Movepick::new_probcut(
                    pos.clone(),
                    tt_move,
                    ply,
                    depth,
                    is_pv,
                    &self.stack,
                    ss,
                    margin,
                    &self.heuristic,
                );
                let probcut_depth = (depth as i32 - PROBCUT_DEPTH_REDUCTION as i32)
                    .clamp(1, depth as i32 - 1) as i8;

                debug_assert!(probcut_depth > 0);

                let probcut_beta = probcut_beta as i16;
                self.stack[ss].move_count = 0;
                loop {
                    let next_move = movepick.next_move();
                    if next_move.is_null() {
                        break;
                    }

                    if next_move.inner == excluded {
                        continue;
                    }

                    self.stack[ss].move_count += 1;
                    self.prefetch(pos, next_move.inner);
                    let new_pos = self.make_move(pos, next_move.inner, key, ss);
                    let mut score = -self.qsearch(
                        &new_pos,
                        -probcut_beta,
                        -probcut_beta + 1,
                        QDEPTH,
                        ss + 1,
                        false,
                    );
                    if score >= probcut_beta && probcut_depth > 0 && !self.timer.stopped() {
                        score = -self.negamax(
                            &new_pos,
                            -probcut_beta,
                            -probcut_beta + 1,
                            probcut_depth,
                            ss + 1,
                            false,
                            !cut_node,
                        );
                    }
                    self.unmake_move(pos, key, ss);

                    if self.timer.stopped() {
                        return 0;
                    }

                    if score >= probcut_beta && !is_win(score) {
                        if !has_excluded {
                            unsafe { &mut *writer }.set(
                                tt_key,
                                next_move.inner,
                                ply,
                                probcut_depth,
                                FLAG_BETA,
                                score,
                                unadjusted_static,
                                self.stack[ss].tt_pv,
                                tt_age,
                            );
                        }

                        stats::inc(Stat::ProbcutCut);
                        return score;
                    }
                }
            }
        }

        if !is_root
            && tt_data.hit
            && (tt_data.flag == FLAG_BETA || tt_data.flag == FLAG_EXACT)
            && !is_decisive(beta)
            && tt_data.depth >= depth - 4
            && is_valid(tt_data.score)
            && !is_decisive(tt_data.score)
            && tt_data.score as i32 >= beta as i32 + self.settings.p_tt_probcut_margin
        {
            stats::inc(Stat::TtProbcutCut);
            return beta;
        }

        self.stack[ss].move_count = 0;
        let mut best_move = Move::NULL_MOVE;

        let mut quiets = MoveList::new();
        let mut captures = MoveList::new();
        let old_alpha = alpha;

        //- negamax alphabeta search
        #[allow(unused_mut, unused_variables)]
        let mut stat_quiets_tried = 0u64;
        let mut movepick = Movepick::new_negamax(
            pos.clone(),
            tt_data.pv,
            ply,
            depth,
            is_pv,
            &self.stack,
            ss,
            self.pawn_key.get(),
            &self.heuristic,
            Some(&mut self.nnue),
        );
        loop {
            let next_move = movepick.next_move();
            if next_move.is_null() {
                break;
            }

            if next_move.inner == excluded {
                continue;
            }

            let is_quiet = pos.is_quiet(next_move.inner);
            self.stack[ss].move_count += 1;
            if !is_root {
                stats::inc(Stat::Moves);
            }
            #[cfg(feature = "stats")]
            if is_quiet {
                stat_quiets_tried += 1;
            }
            let old_nodes = self.nodes;

            let history = if is_quiet {
                movepick.score_quiet(next_move.inner)
            } else {
                movepick.score_capture(next_move.inner)
            };

            //- low depth pruning
            if !is_root && !is_loss(best_score) && !in_check {
                let mut reduction = self.heuristic.get_lmr(self.stack[ss].move_count, depth);
                let scaled_history_score = history * self.settings.p_lmr_history
                    / if is_quiet {
                        self.settings.p_lmr_quiet_div
                    } else {
                        self.settings.p_lmr_capture_div
                    };
                reduction -= scaled_history_score as i32;
                reduction -= (complexity * self.settings.p_lmr_complexity / 200).min(3 * 1024);

                let lmr_depth = (depth as i32 - reduction / 1024).clamp(1, depth as i32);

                //- see pruning
                let see_margin = if is_quiet {
                    self.settings.p_lowdepth_see_quiet_base
                        + self.settings.p_lowdepth_see_quiet_depth * lmr_depth * lmr_depth
                } else {
                    self.settings.p_lowdepth_see_capture_base
                        + self.settings.p_lowdepth_see_capture_depth * lmr_depth
                };
                if !see::see_ge(pos, next_move.inner, (-see_margin).min(0), &self.settings) {
                    stats::inc(Stat::SeePrune);
                    continue;
                }

                //- history prunes
                if is_quiet
                    && next_move.get_score() < -self.settings.p_history_prune * depth as i32
                    && depth < 5
                {
                    stats::inc(Stat::HistoryPrune);
                    continue;
                }

                //- late move pruning
                if !is_pv
                    && is_quiet
                    && !is_win(beta)
                    && self.stack[ss].move_count as i32
                        >= (self.settings.p_lmp_base
                            + self.settings.p_lmp_improving * improving as i32
                            + self.settings.p_lmp_depth * depth as i32 * depth as i32)
                            / 1024
                {
                    stats::inc(Stat::LmpPrune);
                    #[cfg(feature = "stats")]
                    stats::add(
                        Stat::LmpSkipped,
                        stat_remaining_quiets(pos, excluded, stat_quiets_tried),
                    );
                    movepick.skip_quiets();
                    continue;
                }

                //- futility pruning
                let futility_score = tt_static as i32
                    + self.settings.p_lowdepth_fut_quiet_base
                    + self.settings.p_lowdepth_fut_quiet_depth * lmr_depth;
                if is_quiet && lmr_depth < 14 && futility_score < (alpha as i32) {
                    if !is_decisive(best_score)
                        && !is_decisive_i32(futility_score)
                        && futility_score > best_score as i32
                    {
                        best_score = futility_score as i16;
                    }

                    stats::inc(Stat::FutilityPrune);
                    #[cfg(feature = "stats")]
                    stats::add(
                        Stat::FutilitySkipped,
                        stat_remaining_quiets(pos, excluded, stat_quiets_tried),
                    );
                    movepick.skip_quiets();
                    continue;
                }

                //- capture futility pruning
                if !is_quiet
                    && movepick.stage == Stage::BadCapture
                    && lmr_depth < 12
                    && let capture_futility_score = tt_static as i32
                        + self.settings.p_lowdepth_fut_capture_base
                        + self.settings.p_lowdepth_fut_capture_depth * lmr_depth
                        + piece_value(pos.get_captured(next_move.inner), &self.settings)
                    && capture_futility_score < (alpha as i32)
                {
                    if !is_decisive(best_score)
                        && !is_decisive_i32(capture_futility_score)
                        && capture_futility_score > best_score as i32
                    {
                        best_score = capture_futility_score as i16;
                    }

                    stats::inc(Stat::CaptureFutilityPrune);
                    continue;
                }
            }

            //- singular extension
            let mut extension = 0;
            if !is_root && !has_excluded && tt_data.pv == next_move.inner && is_singular {
                let to_beat = tt_data.score - depth as i16;
                let reduced_depth = (depth - 1) / 2;
                self.stack[ss].excluded = tt_data.pv;
                let old_move_count = self.stack[ss].move_count;
                let next_best_score = self.negamax(
                    pos,
                    to_beat - 1,
                    to_beat,
                    reduced_depth,
                    ss,
                    false,
                    cut_node,
                );
                self.stack[ss].move_count = old_move_count;
                self.stack[ss].excluded = Move::NULL_MOVE;

                if self.timer.stopped() {
                    return 0;
                }

                if next_best_score < to_beat {
                    // extend
                    if !is_pv
                        && ((next_best_score as i32)
                            < (to_beat as i32 - self.settings.p_singular_double))
                    {
                        if is_quiet
                            && ((next_best_score as i32)
                                < (to_beat as i32 - self.settings.p_singular_triple))
                        {
                            extension = 3;
                        } else {
                            extension = 2;
                        }
                    } else {
                        extension = 1;
                    }
                } else if next_best_score >= beta {
                    // multi cut
                    stats::inc(Stat::MulticutCut);
                    return next_best_score;
                } else if tt_data.score >= beta {
                    extension = -3 + self.stack[ss].tt_pv as i8;
                } else if cut_node {
                    extension = -2;
                }
            }

            if !is_root {
                stats::inc(Stat::MovesSearched);
            }
            self.prefetch(pos, next_move.inner);
            let new_pos = self.make_move(pos, next_move.inner, key, ss);
            let mut new_depth = (depth + extension - 1).max(0);
            let mut score = 0;

            //- late move reduction
            if depth >= 2 && self.stack[ss].move_count > 1 + is_root as usize {
                let mut reduction = self.settings.p_lmr_offset
                    + self.heuristic.get_lmr(self.stack[ss].move_count, depth);

                // check extension
                if pos.in_check() {
                    reduction -= self.settings.p_lmr_check;
                }

                // cutnode reduction
                if cut_node {
                    reduction += (2 - self.stack[ss].tt_pv as i32) * self.settings.p_lmr_cutnode;

                    // cut node without a tt move
                    if tt_data.pv.is_null() {
                        reduction += self.settings.p_lmr_cutnode_nott;
                    }
                }

                // reduce less in wide (pv) windows
                reduction -=
                    (beta as i32 - alpha as i32) * self.settings.p_lmr_delta / self.root_delta;

                // child cutoff-count reduction
                if !is_root && self.stack[ss + 1].cutoff_count > 6 {
                    reduction += 1024;
                }

                // capture reduction
                if is_tt_capture && is_quiet {
                    reduction += self.settings.p_lmr_capture;
                }

                if !improving {
                    reduction += self.settings.p_lmr_improving;
                }

                if tt_data.depth >= depth {
                    reduction -= self.settings.p_lmr_tt_depth;
                }

                reduction -= (complexity * self.settings.p_lmr_complexity / 200).min(3 * 1024);

                reduction -= (static_complexity * 400 / 200).min(3 * 1024);

                // pv extension
                reduction -= (self.stack[ss].tt_pv as i32 + is_pv as i32) * self.settings.p_lmr_pv;

                // history adjustment
                let scaled_history_score = history * self.settings.p_lmr_history
                    / if is_quiet {
                        self.settings.p_lmr_quiet_div
                    } else {
                        self.settings.p_lmr_capture_div
                    };
                reduction -= scaled_history_score as i32;

                if tt_data.hit && tt_data.flag == FLAG_EXACT {
                    reduction += self.settings.p_lmr_exact;
                }

                if is_valid(tt_static) && is_quiet {
                    reduction += (alpha as i32 - tt_static as i32).clamp(-50, 100)
                        * self.settings.p_lmr_eval_scale;
                }

                reduction /= 1024;
                let reduced_depth =
                    (new_depth as i32 - reduction).clamp(1, new_depth as i32 + 1) as i8;

                self.stack[ss].reduction = new_depth - reduced_depth;

                //- pv search
                score = -self.negamax(
                    &new_pos,
                    -(alpha + 1),
                    -alpha,
                    reduced_depth,
                    ss + 1,
                    false,
                    true,
                );
                self.stack[ss].reduction = 0;

                if score > alpha && reduced_depth < new_depth {
                    if !is_root {
                        //- re-search adjustments
                        if (score as i32) > (best_score as i32 + self.settings.p_research_deeper) {
                            new_depth += 1;
                        } else if (score as i32)
                            < (best_score as i32 + self.settings.p_research_shallower)
                        {
                            new_depth -= 1;
                        }
                    }

                    if reduced_depth < new_depth {
                        score = -self.negamax(
                            &new_pos,
                            -(alpha + 1),
                            -alpha,
                            new_depth,
                            ss + 1,
                            false,
                            !cut_node,
                        );
                    }
                }
            } else if !is_pv || self.stack[ss].move_count > 1 {
                score = -self.negamax(
                    &new_pos,
                    -(alpha + 1),
                    -alpha,
                    new_depth,
                    ss + 1,
                    false,
                    !cut_node,
                );
            }

            if is_pv && (self.stack[ss].move_count == 1 || score > alpha) {
                score = -self.negamax(&new_pos, -beta, -alpha, new_depth, ss + 1, true, false);
            }

            self.unmake_move(pos, key, ss);

            if self.timer.stopped() {
                return 0;
            }

            //- root moves update
            if is_root {
                let root_move = self
                    .root_moves
                    .iter_mut()
                    .find(|rm| rm.pv_list.pv() == next_move.inner)
                    .unwrap();

                root_move.nodes += self.nodes - old_nodes;
                root_move.average_score = if is_valid(root_move.average_score) {
                    lerp(root_move.average_score, score, 0.7)
                } else {
                    score
                };

                if self.stack[ss].move_count == 1 || score > alpha {
                    root_move.score = score;
                    root_move
                        .pv_list
                        .set(&root_move.pv_list.pv(), &self.stack[ss + 1].pv_list);
                } else {
                    // fail-low cannot be ordered
                    root_move.score = -VALUE_INF;
                }
            }

            if score > best_score {
                best_score = score;

                if score > alpha {
                    best_move = next_move.inner;

                    if is_pv && !is_root {
                        let (current, next) = self.stack.split_at_mut(ss + 1);
                        current[ss].pv_list.set(&best_move, &next[0].pv_list);
                    }

                    if score >= beta {
                        self.stack[ss].cutoff_count = self.stack[ss].cutoff_count.saturating_add(1);
                        break;
                    }

                    alpha = score;

                    if tt_data.pv != best_move {
                        unsafe { &mut *writer }.set(
                            tt_key,
                            best_move,
                            ply,
                            depth,
                            FLAG_BETA,
                            best_score,
                            unadjusted_static,
                            self.stack[ss].tt_pv,
                            tt_age,
                        );
                    }
                }
            }

            if next_move.inner != best_move {
                if is_quiet {
                    quiets.push(next_move.inner);
                } else {
                    captures.push(next_move.inner);
                }
            }
        }

        if is_pv {
            best_score = best_score.min(max_score);
        }

        if self.stack[ss].move_count == 0 {
            if has_excluded {
                return alpha;
            } else if in_check {
                return lose_in(ply);
            } else {
                return VALUE_DRAW;
            }
        } else if best_score >= beta {
            let history_depth =
                (depth + (best_score as i32 > beta as i32 + 200) as i8 - in_check as i8).max(1);
            self.heuristic.update_history(
                pos,
                history_depth,
                1,
                ply,
                best_move,
                &self.stack,
                ss,
                self.pawn_key.get(),
                &captures,
                &quiets,
            );
        }

        //- tt_pv propagation
        if best_score < old_alpha {
            self.stack[ss].tt_pv = self.stack[ss].tt_pv || self.stack[ss - 1].tt_pv;
        }

        let flag = if best_score >= beta {
            FLAG_BETA
        } else if is_pv && !best_move.is_null() {
            FLAG_EXACT
        } else {
            FLAG_ALPHA
        };

        if !has_excluded {
            //- tt update
            unsafe { &mut *writer }.set(
                tt_key,
                best_move,
                ply,
                depth,
                flag,
                best_score,
                unadjusted_static,
                self.stack[ss].tt_pv,
                tt_age,
            );
        }

        //- correction history
        let adjusted_static = self.stack[ss].adjusted_static;
        if is_valid(self.stack[ss].adjusted_static)
            && !in_check
            && !has_excluded
            // pv not a capture
            && !(!best_move.is_null() && !pos.is_quiet(best_move))
            && (flag == FLAG_EXACT || (best_score >= adjusted_static && flag == FLAG_BETA) || (best_score < adjusted_static && flag == FLAG_ALPHA))
        {
            let bonus = ((best_score as i32 - adjusted_static as i32) * depth as i32
                / self.settings.p_corr_update_div)
                .clamp(
                    -self.settings.p_corr_bonus_max,
                    self.settings.p_corr_bonus_max,
                ) as i16;

            self.heuristic
                .get_pawn_corrhist(pos, self.pawn_key.get())
                .add(bonus);

            let [white, black] = self.pawn_key.get_colored();
            self.heuristic.get_white_corrhist(pos, white).add(bonus);
            self.heuristic.get_black_corrhist(pos, black).add(bonus);
            self.heuristic
                .get_major_corrhist(pos, self.pawn_key.get_major())
                .add(bonus);
            self.heuristic
                .get_minor_corrhist(pos, self.pawn_key.get_minor())
                .add(bonus);

            let prev = self.stack[ss - 1].m;
            if !prev.is_null() && !self.stack[ss - 2].m.is_null() {
                self.heuristic
                    .get_cont_corrhist(self.stack[ss - 2].cont_corrhist)
                    [self.stack[ss - 1].piece.unwrap().index()][prev.to as usize]
                    .add(bonus);
            }

            let prev = self.stack[ss - 3].m;
            if !prev.is_null() && !self.stack[ss - 4].m.is_null() {
                self.heuristic
                    .get_cont_corrhist(self.stack[ss - 4].cont_corrhist)
                    [self.stack[ss - 3].piece.unwrap().index()][prev.to as usize]
                    .add(bonus / 2);
            }
        }

        best_score
    }

    fn static_correction(&mut self, pos: &Board, static_score: i16, ss: usize) -> i16 {
        let mut correction = 0;
        correction += self.settings.p_corr_pawn_weight
            * self
                .heuristic
                .get_pawn_corrhist(pos, self.pawn_key.get())
                .get() as i32
            / 512;

        let [white, black] = self.pawn_key.get_colored();
        correction += self.settings.p_corr_nonpawn_weight
            * self.heuristic.get_white_corrhist(pos, white).get() as i32
            / 512;
        correction += self.settings.p_corr_nonpawn_weight
            * self.heuristic.get_black_corrhist(pos, black).get() as i32
            / 512;
        correction += self.settings.p_corr_major_weight
            * self
                .heuristic
                .get_major_corrhist(pos, self.pawn_key.get_major())
                .get() as i32
            / 512;
        correction += self.settings.p_corr_minor_weight
            * self
                .heuristic
                .get_minor_corrhist(pos, self.pawn_key.get_minor())
                .get() as i32
            / 512;

        let prev = self.stack[ss - 1].m;
        if !prev.is_null() {
            correction += self.settings.p_corr_cont1_weight
                * self
                    .heuristic
                    .get_cont_corrhist(self.stack[ss - 2].cont_corrhist)
                    [self.stack[ss - 1].piece.unwrap().index()][prev.to as usize]
                    .get() as i32
                / 512;
        }

        let prev = self.stack[ss - 3].m;
        if !prev.is_null() {
            correction += self.settings.p_corr_cont3_weight
                * self
                    .heuristic
                    .get_cont_corrhist(self.stack[ss - 4].cont_corrhist)
                    [self.stack[ss - 3].piece.unwrap().index()][prev.to as usize]
                    .get() as i32
                / 512;
        }

        // max 100
        let stage = 10 * pos.pieces(Piece::Queen).len()
            + 5 * pos.pieces(Piece::Rook).len()
            + 3 * pos.pieces(Piece::Bishop).len()
            + 3 * pos.pieces(Piece::Knight).len()
            + 2 * pos.pieces(Piece::Pawn).len();

        let correction = correction * (stage as i32 + 100) / 100;
        (static_score as i32 + correction).clamp(-VALUE_EVAL as i32, VALUE_EVAL as i32) as i16
    }

    pub fn search(&mut self, startpos: Board, moves: Vec<Move>) -> SearchResult {
        self.nodes = 0;
        self.tb_hits = 0;
        self.key_stack.clear();
        self.table.get().next_search();
        self.heuristic.next_search();

        // history tracking
        let mut pos = startpos;
        for m in moves.iter() {
            let key = pos.correct_hash();
            if pos.halfmove_clock() == 0 {
                self.key_stack.clear();
            };
            self.key_stack.push(key);
            pos.play_unchecked(*m);
        }

        self.startpos = pos.clone();
        self.nnue.init(&pos);
        self.pawn_key.init(&pos);

        // root moves
        let mut root_moves = vec![];
        for m in pos.get_legal_moves().iter() {
            root_moves.push(RootMove::new(&m));
        }
        self.root_moves = root_moves.into_boxed_slice();
        assert!(!self.root_moves.is_empty(), "root moves is empty");

        // poll root
        if can_probe_tablebase(&pos, true)
            && let Some(tb) = &self.tb
            && tb.test(&pos)
            && let Some((score, m)) = tb.query_root(&pos)
        {
            println!(
                "info depth {} score cp {} time {} pv {}",
                MAX_DEPTH,
                score,
                0,
                m.to_uci(&pos)
            );
            self.timer.wait_ponder();
            println!("bestmove {}", m.to_uci(&pos));
            return SearchResult {
                root: RootMove::new(&m),
                depth: MAX_DEPTH,
            };
        }

        // search stack
        for i in 0..SS_SIZE_PRE {
            self.stack[i] = SearchStack::new();
            self.stack[i].key = self.key_stack.get_prev(SS_SIZE_PRE - i - 1).unwrap_or(0);
        }
        for i in 0..(SS_SIZE - SS_SIZE_PRE) {
            self.stack[SS_SIZE_PRE + i] = SearchStack::new_ply(i as i8);
        }

        let mut instability = 0;
        let mut last_best_move = Move::NULL_MOVE;
        let mut last_best_score = VALUE_NONE;

        // iterative deepening
        let mut depth = 1;
        while depth <= self.timer.max_depth.load(Ordering::Relaxed) {
            let mut alpha = -VALUE_INF;
            let mut beta = VALUE_INF;

            if self.root_moves.len() == 1 && depth >= 2 {
                break;
            }

            let average_score = self.root_moves[0].average_score;
            let mut window = if is_valid(average_score) {
                self.settings.p_asp_window
                    + (average_score as i32 * average_score as i32
                        / self.settings.p_asp_score_scale)
            } else {
                self.settings.p_asp_window
            };

            assert!(window >= 0, "window must be >= 0");

            if depth >= ASP_WINDOW_MIN_DEPTH {
                alpha =
                    (-VALUE_INF as i32).max(self.root_moves[0].score as i32 - window as i32) as i16;
                beta =
                    (VALUE_INF as i32).min(self.root_moves[0].score as i32 + window as i32) as i16;
            }

            let mut fail_highs = 0;

            // asp window
            loop {
                assert!(alpha < beta, "alpha beta invariance {} {}", alpha, beta);
                let reduced_depth = (depth - fail_highs).max(1);
                self.root_depth = reduced_depth;
                self.root_delta = (beta as i32 - alpha as i32).max(1);
                let score =
                    self.negamax(&pos, alpha, beta, reduced_depth, SS_SIZE_PRE, true, false);
                self.sort_root_moves();

                if self.timer.stopped() {
                    break;
                }

                if score <= alpha {
                    beta = avg(alpha, beta);
                    alpha = (-VALUE_INF as i32).max(score as i32 - window as i32) as i16;
                    fail_highs = 0;

                    window += (window / self.settings.p_asp_fail_low_div).max(1);
                } else if score >= beta {
                    beta = (VALUE_INF as i32).min(score as i32 + window as i32) as i16;
                    window += (window / self.settings.p_asp_fail_high_div).max(1);
                    fail_highs = (fail_highs + 1).min(3);
                } else {
                    break;
                }
            }

            // force exit
            if self.timer.stopped() {
                break;
            }

            let best = self.root_moves[0].pv_list.pv();
            let best_score = self.root_moves[0].score;
            let mut factors = 1.0;
            if depth > 1 {
                if best != last_best_move {
                    instability = (instability + 1).min(8);
                } else {
                    instability = 0;
                }

                let instability_factor = instability as f64 * 0.02;
                let score_factor =
                    ((best_score as f64 - last_best_score as f64) * -0.002).clamp(-0.3, 0.3);

                let prev_score_factor = if let Some(prev_score) = self.prev_score {
                    ((best_score as f64 - prev_score as f64) * -0.002).clamp(-0.3, 0.3)
                } else {
                    0.0
                };

                let best_node_fraction =
                    self.root_moves[0].nodes as f64 / (self.nodes as f64).max(1.0);
                let nodes_factor = (1.5 - best_node_fraction) * 1.35;
                factors *= (1.0 + instability_factor)
                    * (1.0 + score_factor)
                    * (1.0 + prev_score_factor)
                    * nodes_factor;
            }
            last_best_move = best;
            last_best_score = best_score;

            let delta = self.timer.delta();
            let nps = self.nodes * 1000 / delta.max(1) as i64;
            let score = self.root_moves[0].score;
            let score_str = format_uci_score(score);
            print!(
                "info depth {} score {} nodes {} time {} nps {} hashfull {} tbhits {} pv",
                depth,
                score_str,
                self.nodes,
                delta,
                nps,
                self.table.clone().get().hashfull(),
                self.tb_hits
            );

            let mut next_pos = pos.clone();
            for m in self.root_moves[0].pv_list.get_moves().iter() {
                print!(" {}", m.to_uci(&next_pos));
                next_pos.play_unchecked(*m);
            }
            println!("");

            // opt exit
            if self
                .timer
                .test((self.timer.opt_time.load(Ordering::Relaxed) as f64 * factors) as i64)
            {
                break;
            }

            depth += 1;
        }

        let result = SearchResult {
            root: self.root_moves[0].clone(),
            depth,
        };
        println!("info time {}", self.timer.delta());

        self.timer.wait_ponder();

        let best_move = result.root.pv_list.pv();
        if result.root.pv_list.len() >= 2 {
            let ponder = result.root.pv_list.get(1);
            let mut next_pos = pos.clone();
            next_pos.play_unchecked(best_move.clone());
            println!(
                "bestmove {} ponder {}",
                best_move.to_uci(&pos),
                ponder.to_uci(&next_pos)
            );
        } else {
            println!("bestmove {} ", best_move.to_uci(&pos));
        }

        self.prev_score = Some(result.root.score);

        result
    }
}

#[cfg(test)]
mod tests;

#[cfg(feature = "stats")]
fn stat_remaining_quiets(pos: &Board, excluded: Move, tried: u64) -> u64 {
    let mut total = 0u64;
    pos.generate_moves(|ml| {
        for m in ml {
            if m != excluded && pos.is_quiet(m) {
                total += 1;
            }
        }
        false
    });
    total.saturating_sub(tried)
}
