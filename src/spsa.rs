macro_rules! define {
    ($($name:ident: $type:ty = $default:expr, $min:expr, $max:expr, $step:expr),* $(,)?) => {
        #[derive(Clone, Debug)]
        pub struct Parameters {
            $(pub $name: $type,)*
        }

        impl Default for Parameters {
            fn default() -> Self {
                Self {
                    $($name: $default,)*
                }
            }
        }

        #[cfg(test)]
        #[test]
        fn parameter_ranges_and_uci_application() {
            let mut parameters = Parameters::default();
            $(
                assert!($min <= $default && $default <= $max, "{}", stringify!($name));
                assert!($step > 0, "{}", stringify!($name));
                parameters.uci_apply(stringify!($name), &($min as i64 - 1).to_string());
                assert_eq!(parameters.$name, $min);
                parameters.uci_apply(stringify!($name), &($max as i64 + 1).to_string());
                assert_eq!(parameters.$name, $max);
                parameters.uci_apply(stringify!($name), &$default.to_string());
                assert_eq!(parameters.$name, $default);
            )*
        }

        impl Parameters {
            pub fn option_range(name: &str) -> Option<(i32, i32, i32)> {
                match name {
                    $(stringify!($name) => Some(($default, $min, $max)),)*
                    _ => None,
                }
            }

            pub fn uci_apply(&mut self, name: &str, value: &str) {
                match name {
                    $(stringify!($name) => {
                        self.$name = value.parse::<$type>().unwrap().clamp($min, $max);
                    })*
                    _ => panic!("unexpected name {}", name),
                }
            }

            pub fn uci_text() -> String {
                let mut s = String::new();
                $(
                    s.push_str(&format!("option name {} type spin default {} min {} max {}\n",
                                        stringify!($name), $default, $min, $max));
                )*
                s
            }

            pub fn uci_json() -> String {
                let mut s = String::new();
                $(
                    s.push_str(&format!("\"{}\": {{ \"value\": {}, \"min_value\": {}, \"max_value\": {}, \"step\": {} }},",
                                       stringify!($name), $default, $min, $max, $step));
                )*

                if s.len() > 0 {
                   s.pop();
                }
                s
            }
            pub fn uci_leela() -> String {
                let mut s = String::new();
                $(
                    s.push_str(&format!("\"{}\": \"Integer({}, {})\",\n",
                                       stringify!($name), $min, $max));
                )*

                if s.len() > 1 {
                   s.pop();
                   s.pop();
                }
                s
            }
        }
    };
}

define! {
    p_test: i32 = 100, 0, 200, 10,

    // lmr
    p_lmr_check: i32 = 785, 400, 1300, 300,
    p_lmr_cutnode: i32 = 1150, 500, 2000, 300,
    p_lmr_capture: i32 = 357, 300, 700, 300,
    p_lmr_improving: i32 = 1087, 500, 2000, 300,
    p_lmr_tt_depth: i32 = 850, 200, 1800, 300,
    p_lmr_pv: i32 = 1112, 300, 2000, 300,
    p_lmr_complexity: i32 = 1175, 200, 2000, 300,
    p_lmr_history: i32 = 980, 600, 1500, 300,
    p_lmr_quiet_div: i32 = 7515, 3500, 15000, 300,
    p_lmr_capture_div: i32 = 13053, 6000, 22000, 300,

    // probcut
    p_probcut_beta : i32 = 205, 100, 300, 20,
    p_probcut_margin : i32 = 674, 150, 1100, 20,

    // low depth
    p_lowdepth_see_quiet_base : i32 = 46, 25, 100, 10,
    p_lowdepth_see_quiet_depth : i32 = 44, 10, 100, 10,
    p_lowdepth_see_capture_base : i32 = 97, 50, 200, 10,
    p_lowdepth_see_capture_depth : i32 = 122, 50, 200, 10,
    p_lowdepth_fut_quiet_base : i32 = 118, 10, 300, 10,
    p_lowdepth_fut_quiet_depth : i32 = 107, 40, 300, 10,
    p_lowdepth_fut_capture_base : i32 = 107, 10, 300, 10,
    p_lowdepth_fut_capture_depth : i32 = 94, 30, 300, 10,

    // singular extension
    p_singular_double : i32 = 19, 0, 100, 10,
    p_singular_triple : i32 = 171, 50, 400, 10,

    // LMR table and re-search
    p_lmr_base: i32 = 99, 50, 150, 5,
    p_lmr_divisor: i32 = 307, 200, 500, 15,
    p_lmr_offset: i32 = 500, 0, 1024, 64,
    p_lmr_exact: i32 = 1683, 500, 2500, 100,
    p_lmr_eval_scale: i32 = 4, 0, 8, 1,
    p_research_deeper: i32 = 48, 20, 100, 5,
    p_research_shallower: i32 = 5, 0, 20, 2,
    p_lmr_delta: i32 = 759, 0, 2500, 75,
    p_lmr_cutnode_nott: i32 = 905, 0, 2500, 100,

    // Razoring, reverse futility, and null move
    p_razor_margin: i32 = 300, 150, 450, 15,
    p_rfp_quad: i32 = 6, 0, 15, 1,
    p_rfp_depth: i32 = 36, 5, 100, 5,
    p_rfp_improving: i32 = 53, 0, 120, 8,
    p_rfp_complexity_div: i32 = 4, 2, 8, 1,
    p_nmp_margin: i32 = 180, 100, 350, 15,
    p_nmp_margin_depth: i32 = 23, 10, 40, 2,
    p_nmp_margin_pv: i32 = 100, 0, 200, 10,
    p_nmp_base: i32 = 6, 3, 9, 1,
    p_nmp_depth_div: i32 = 4, 2, 8, 1,
    p_nmp_eval_div: i32 = 323, 150, 600, 20,
    p_nmp_eval_max: i32 = 6, 2, 9, 1,
    p_nmp_improving: i32 = 1, 0, 3, 1,
    p_nmp_material: i32 = 600, 300, 1000, 25,
    p_tt_probcut_margin: i32 = 450, 250, 750, 25,

    // Late move/history pruning, quiescence, aspiration
    p_history_prune: i32 = 3307, 1500, 5000, 200,
    p_lmp_base: i32 = 3281, 1400, 4200, 150,
    p_lmp_improving: i32 = 945, 0, 2000, 100,
    p_lmp_depth: i32 = 1328, 650, 2000, 80,
    p_qsee_margin: i32 = 47, 0, 200, 5,
    p_qhistory_bonus: i32 = 198, 100, 400, 10,
    p_qhistory_check: i32 = 101, 0, 101, 5,
    p_asp_window: i32 = 12, 6, 40, 2,
    p_asp_score_scale: i32 = 23000, 10000, 50000, 2000,
    p_asp_fail_low_div: i32 = 6, 2, 10, 1,
    p_asp_fail_high_div: i32 = 3, 2, 8, 1,

    // Quiet and capture history learning
    p_history_bonus_depth: i32 = 178, 90, 300, 10,
    p_history_bonus_base: i32 = 17, 0, 100, 5,
    p_history_bonus_max: i32 = 2040, 1000, 4000, 100,
    p_history_malus_depth: i32 = 194, 90, 320, 10,
    p_history_malus_base: i32 = 32, 0, 80, 5,
    p_history_malus_max: i32 = 1941, 1000, 4000, 100,
    p_capture_bonus_depth: i32 = 176, 90, 300, 10,
    p_capture_bonus_base: i32 = 14, 0, 100, 5,
    p_capture_bonus_max: i32 = 1946, 1000, 4000, 100,
    p_capture_malus_depth: i32 = 187, 90, 320, 10,
    p_capture_malus_base: i32 = 26, 0, 80, 5,
    p_capture_malus_max: i32 = 1748, 1000, 4000, 100,

    // Move ordering weights
    p_history_main_weight: i32 = 958, 512, 1536, 64,
    p_history_pawn_weight: i32 = 1077, 512, 1536, 64,
    p_history_lowply_weight: i32 = 2019, 1024, 3072, 128,
    p_history_cont1_weight: i32 = 1062, 512, 1536, 64,
    p_history_cont2_weight: i32 = 1008, 450, 1350, 64,
    p_history_cont4_weight: i32 = 643, 350, 1050, 48,
    p_history_cont6_weight: i32 = 405, 200, 800, 32,
    p_capture_lowply_weight: i32 = 1034, 512, 1536, 64,
    p_mvv_multiplier: i32 = 8, 4, 16, 1,
    p_lva_divisor: i32 = 8, 4, 16, 1,
    p_good_capture_see_div: i32 = 37, 16, 64, 2,
    p_threat_penalty: i32 = 2853, 1500, 4500, 200,
    p_escape_minor: i32 = 2966, 1500, 4500, 200,
    p_escape_rook: i32 = 4947, 2500, 7500, 300,
    p_escape_queen: i32 = 7214, 3500, 10000, 400,
    p_check_bonus: i32 = 5039, 2500, 7500, 300,

    // Correction history weights and learning
    p_corr_pawn_weight: i32 = 41, 8, 64, 2,
    p_corr_nonpawn_weight: i32 = 36, 6, 48, 2,
    p_corr_major_weight: i32 = 31, 6, 48, 2,
    p_corr_minor_weight: i32 = 32, 6, 48, 2,
    p_corr_cont1_weight: i32 = 38, 6, 48, 2,
    p_corr_cont3_weight: i32 = 18, 3, 24, 1,
    p_corr_update_div: i32 = 8, 4, 16, 1,
    p_corr_bonus_max: i32 = 254, 128, 512, 16,

    // material values used by SEE, ordering, capture futility and NMP
    p_value_pawn: i32 = 97, 70, 140, 5,
    p_value_knight: i32 = 337, 250, 390, 10,
    p_value_bishop: i32 = 334, 270, 420, 10,
    p_value_rook: i32 = 596, 480, 760, 20,
    p_value_queen: i32 = 1211, 1000, 1500, 40,
}

impl Parameters {
    #[inline]
    pub fn piece_value(&self, piece: cozy_chess::Piece) -> i32 {
        use cozy_chess::Piece;
        match piece {
            Piece::Pawn => self.p_value_pawn,
            Piece::Knight => self.p_value_knight,
            Piece::Bishop => self.p_value_bishop,
            Piece::Rook => self.p_value_rook,
            Piece::Queen => self.p_value_queen,
            Piece::King => 1500,
        }
    }
}
