//! Layer 0 trusted arithmetic core, canonical SSA Value-DAG, lifter, and replay verifier.

pub mod arith;
pub mod dag;
pub mod io;
pub mod lift;
pub mod types;
pub mod zobrist;

pub use arith::checked_apply;
pub use dag::{Node, NodeKind, ValueDag};
pub use io::{load_practice_puzzles_csv, load_puzzles_csv, load_submission_csv};
pub use lift::{VerifyStats, lift_program_to_dag, verify_dag, verify_program};
pub use types::{
    CandidateDag, DesignTier, Family, Instruction, LinearProgram, MAX_CELL_BYTES, MAX_INSTRUCTIONS,
    MAX_REGS, MAX_VALUE_LIMIT, NodeId, Op, PracticePuzzle, Puzzle, Reg, VerifyError,
};
