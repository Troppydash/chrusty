use std::env;

use crate::engine::Engine;
mod cuckoo;
mod engine;
mod ext;
mod helpers;
mod heuristic;
mod movepick;
mod nnue;
mod param;
mod rep;
mod rl;
mod see;
mod sort;
mod spsa;
mod stats;
mod stack;
mod tb;
mod timer;
mod tt;
mod uci;
mod threats;

fn main() {
    cuckoo::init();
    nnue::init();
    let args: Vec<String> = env::args().collect();
    uci::start(args);
}
