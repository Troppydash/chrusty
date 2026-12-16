use crate::ext::ExtMove;
use crate::nnue::NNUE;
use crate::param::{MAX_DEPTH, MAX_NODES, MAX_TIME};
use crate::rl::Policy;
use crate::spsa::Parameters;
use crate::tb::TableBase;
use crate::timer::Timer;
use crate::tt::{Table, TablePtr};
use crate::{Engine, sort, spsa, stats};
use std::process::exit;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use cozy_chess::Board;
use cozy_chess::Move;
use rustyline::DefaultEditor;

pub const DEFAULT_TT_SIZE: usize = 16;

pub struct SearchLimits {
    pub max_depths: i8,
    pub max_nodes: i64,
    pub max_time: i64,
    pub opt_time: i64,
    pub ponder: bool,
}

impl SearchLimits {
    pub fn new() -> Self {
        Self {
            max_depths: MAX_DEPTH,
            max_nodes: MAX_NODES,
            max_time: MAX_TIME,
            opt_time: MAX_TIME,
            ponder: false,
        }
    }
}

struct AsyncEngine {
    timer: Arc<Timer>,
    engine: Arc<Mutex<Engine>>,
    handle: Option<JoinHandle<()>>,
    table: Box<Table>,
    parameter: spsa::Parameters,
    max_time: i64,
}

impl AsyncEngine {
    fn new() -> Self {
        let timer = Arc::new(Timer::new());
        let mut table = Box::new(Table::new(DEFAULT_TT_SIZE));
        let table_ptr = TablePtr::from_table(&mut table);
        let engine = Arc::new(Mutex::new(Engine::new(timer.clone(), table_ptr)));
        let parameter = spsa::Parameters::default();
        Self {
            timer,
            engine,
            handle: None,
            table,
            parameter,
            max_time: 0,
        }
    }

    fn newgame(&mut self) {
        self.engine.lock().unwrap().newgame();
        self.table.clear();
    }

    fn start_timer(&mut self, limits: &SearchLimits) {
        self.timer
            .max_depth
            .store(limits.max_depths, Ordering::Relaxed);
        self.timer
            .max_nodes
            .store(limits.max_nodes, Ordering::Relaxed);
        self.timer
            .opt_time
            .store(limits.opt_time, Ordering::Relaxed);
        self.max_time = limits.max_time;
        self.timer.start(limits.max_time, limits.ponder);
    }

    fn search(&mut self, startpos: Board, moves: Vec<Move>) {
        let engine = self.engine.clone();
        self.handle = Some(thread::spawn(move || {
            engine.lock().unwrap().search(startpos, moves);
        }));
    }

    fn stop(&mut self) {
        let handle = std::mem::take(&mut self.handle); // self.handle = None
        assert!(self.handle.is_none());

        if let Some(handle) = handle {
            self.timer.force_stop();
            handle.join().unwrap();
        }
    }

    fn wait(&mut self) {
        let handle = std::mem::take(&mut self.handle); // self.handle = None
        assert!(self.handle.is_none());

        if let Some(handle) = handle {
            handle.join().unwrap();
        }
    }

    fn ponderhit(&mut self) {
        // no effect if already stopped somehow
        self.timer.ponderhit(self.max_time);
    }

    fn resize_table(&mut self, size_in_mbytes: usize) {
        self.table.resize(size_in_mbytes);
    }

    fn set_parameter(&mut self, name: &str, value: &str) {
        self.parameter.uci_apply(name, value);
        self.engine.lock().unwrap().set_settings(&self.parameter);
    }

    fn set_parameters(&mut self, parameters: Parameters) {
        self.stop();
        self.parameter = parameters;
        self.engine.lock().unwrap().set_settings(&self.parameter);
    }

    fn set_tb(&mut self, path: &str) {
        // force drop tb
        self.engine.lock().unwrap().set_tb(None);
        self.engine
            .lock()
            .unwrap()
            .set_tb(Some(TableBase::new(path)));
    }
}

impl Drop for AsyncEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn start(args: Vec<String>) {
    let mut async_engine = AsyncEngine::new();
    let mut rl = DefaultEditor::new().unwrap();
    let mut startpos = Board::startpos();
    let mut pos = Board::startpos();
    let mut moves = vec![];

    let mut saved_net: Option<NNUE> = None;
    let mut policy: Option<Policy> = None;

    let mut process_line = |line: &String| -> () {
        let parts = line.split_whitespace().collect::<Vec<&str>>();
        if parts.len() == 0 {
            println!("warn empty input");
            return;
        }
        match parts[0] {
            "quit" => {
                exit(0);
            }
            "uci" => {
                println!("id name Chrusty");
                println!("id authors A Chinese boy and a Vietnamese man");
                println!("");
                println!("option name Threads type spin default 1 min 1 max 1");
                println!(
                    "option name Hash type spin default {} min 8 max 16000",
                    DEFAULT_TT_SIZE
                );
                println!("option name SyzygyPath type string default <empty>");
                println!("option name ClearHash type button");
                println!("option name Policy type string");

                println!("{}", spsa::Parameters::uci_text());
                println!("uciok");
            }
            "tune" => match parts[1] {
                "json" => {
                    println!("{}", spsa::Parameters::uci_json());
                }
                "leela" => {
                    println!("{}", spsa::Parameters::uci_leela());
                }
                _ => println!("unknown tune type {}", parts[1]),
            },
            "position" => {
                // position startpos moves <move1> <move2>
                // position fen <fen> moves <move1> <move2>

                let offset;
                match parts[1] {
                    "startpos" => {
                        startpos = Board::startpos();
                        offset = 3;
                    }
                    "fen" => {
                        let fen = format!(
                            "{} {} {} {} {} {}",
                            parts[2], parts[3], parts[4], parts[5], parts[6], parts[7]
                        );
                        startpos = Board::from_fen(&fen, false).unwrap();
                        offset = 9;
                    }
                    _ => {
                        panic!("unknown position type {}", parts[1]);
                    }
                }

                moves.clear();
                pos = startpos.clone();
                for i in offset..parts.len() {
                    let m = Move::from_uci(parts[i], &pos);
                    moves.push(m);
                    pos.play_unchecked(m);
                }
            }
            "go" => {
                // go [movetime 1000 depth 10 nodes 10000] [wtime 35000 winc 100 btime 1000 binc 100]
                let mut search_limits = SearchLimits::new();
                let mut is_competitive = false;
                let mut wtime = 0;
                let mut winc = 0;
                let mut btime = 0;
                let mut binc = 0;
                let mut ponder = false;

                let mut i = 1;
                while i < parts.len() {
                    match parts[i] {
                        "depth" => {
                            search_limits.max_depths = parts[i + 1]
                                .parse::<i32>()
                                .unwrap()
                                .clamp(1, MAX_DEPTH as i32)
                                as i8;
                            i += 2;
                        }
                        "nodes" => {
                            search_limits.max_nodes = parts[i + 1].parse::<i64>().unwrap();
                            i += 2;
                        }
                        "movetime" => {
                            let time = parts[i + 1].parse::<i64>().unwrap();
                            search_limits.opt_time = time;
                            search_limits.max_time = time;
                            i += 2;
                        }
                        "wtime" => {
                            is_competitive = true;
                            wtime = parts[i + 1].parse::<i64>().unwrap();
                            i += 2;
                        }
                        "winc" => {
                            is_competitive = true;
                            winc = parts[i + 1].parse::<i64>().unwrap();
                            i += 2;
                        }

                        "btime" => {
                            is_competitive = true;
                            btime = parts[i + 1].parse::<i64>().unwrap();
                            i += 2;
                        }
                        "binc" => {
                            is_competitive = true;
                            binc = parts[i + 1].parse::<i64>().unwrap();
                            i += 2;
                        }
                        "ponder" => {
                            ponder = true;
                            i += 1;
                        }
                        _ => {
                            println!("unknown option {}, skipping", parts[i]);
                            i += 1;
                        }
                    }
                }

                if is_competitive {
                    let (time, inc) = match pos.side_to_move() {
                        cozy_chess::Color::White => (wtime, winc),
                        cozy_chess::Color::Black => (btime, binc),
                    };

                    let (opt_time, max_time) = Timer::plan(moves.len(), 0, time, inc);
                    search_limits.opt_time = opt_time;
                    search_limits.max_time = max_time;
                    search_limits.ponder = ponder;

                    if let Some(policy) = &policy
                        && let Some(net) = &mut saved_net
                    {
                        net.init(&pos);
                        let nnue_eval = net.evaluate(&pos);
                        let settings = policy.infer(&startpos, nnue_eval, &moves).unwrap();
                        async_engine.set_parameters(settings);
                    }
                }

                async_engine.stop();
                async_engine.start_timer(&search_limits);
                async_engine.search(startpos.clone(), moves.clone());
            }
            "stats" => {
                stats::dump();
            }
            "statsreset" => {
                stats::reset();
            }
            "ponderhit" => {
                async_engine.ponderhit();
            }
            "wait" => {
                async_engine.wait();
            }
            "stop" => {
                async_engine.stop();
            }
            "eval" => {
                let fen = format!(
                    "{} {} {} {} {} {}",
                    parts[1], parts[2], parts[3], parts[4], parts[5], parts[6]
                );
                let board = Board::from_fen(&fen, false).unwrap();
                let net = saved_net.get_or_insert_with(NNUE::new);
                net.init(&board);
                println!("info score {}", net.evaluate(&board));
            }
            "setoption" => {
                // setoption name <name> value <value>
                match parts[2] {
                    "Threads" => {}
                    "Hash" => {
                        async_engine.wait();
                        let size = parts[4].parse::<usize>().unwrap();
                        async_engine.resize_table(size);
                    }
                    "SyzygyPath" => {
                        async_engine.wait();
                        async_engine.set_tb(parts[4]);
                    }
                    "ClearHash" => {
                        async_engine.wait();
                        async_engine.newgame();
                    }
                    "Policy" => {
                        policy = Some(Policy::load(parts[4]).unwrap());
                        saved_net = Some(NNUE::new());
                    }
                    _ => {
                        if parts[2].starts_with("p_") {
                            async_engine.set_parameter(parts[2], parts[4]);
                        } else {
                            println!("unknown option {}, skipping", parts[2]);
                        }
                    }
                }
            }
            "ucinewgame" => {
                async_engine.newgame();
            }
            "isready" => {
                println!("readyok");
            }
            "sort" => {
                sort::start(parts[1], parts[2].parse::<usize>().unwrap());
            }
            _ => {
                println!("warn unknown command {}", parts[0]);
            }
        }
    };

    for arg in args.iter().skip(1) {
        process_line(arg);
    }

    loop {
        let line = rl.readline("");
        let line = match line {
            Err(_) => {
                break;
            }
            Ok(line) => line,
        };

        rl.add_history_entry(&line).unwrap();
        process_line(&line);
    }
}
