//! Program-to-DAG SSA lifter and independent zero-trust replay verifiers.

use hashbrown::HashSet;

use crate::arith::checked_apply;
use crate::dag::{NodeKind, ValueDag};
use crate::types::{
    LinearProgram, MAX_CELL_BYTES, MAX_INSTRUCTIONS, MAX_REGS, NodeId, Puzzle, Reg, VerifyError,
};

/// Summary metrics reported by [`verify_program`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyStats {
    /// Number of instructions replayed.
    pub instructions: usize,
    /// Serialized JSON UTF-8 byte length.
    pub cell_bytes: usize,
    /// Number of distinct targets already covered at initialization.
    pub covered_at_start: usize,
    /// Maximum number of defined registers simultaneously occupied during replay.
    pub max_defined_regs: u8,
}

/// Independently replays `program` against raw `puzzle` rules without touching `ValueDag`.
pub fn verify_program(
    puzzle: &Puzzle,
    program: &LinearProgram,
) -> Result<VerifyStats, VerifyError> {
    puzzle.validate_spec()?;

    if program.len() > MAX_INSTRUCTIONS {
        return Err(VerifyError::TooManyInstructions {
            len: program.len(),
            limit: MAX_INSTRUCTIONS,
        });
    }
    let cell_bytes = program.compact_json_len();
    if cell_bytes > MAX_CELL_BYTES {
        return Err(VerifyError::CellBytesExceeded {
            bytes: cell_bytes,
            limit: MAX_CELL_BYTES,
        });
    }

    let mut regs: [Option<u64>; MAX_REGS] = [None; MAX_REGS];
    for (idx, &val) in puzzle.starting_values.iter().enumerate() {
        regs[idx] = Some(val);
    }
    let mut defined_count = puzzle.starting_values.len() as u8;
    let mut max_defined = defined_count;

    let mut remaining: HashSet<u64> = puzzle.targets.iter().copied().collect();
    let initial_rem = remaining.len();
    for &val in &puzzle.starting_values {
        remaining.remove(&val);
    }
    let covered_at_start = initial_rem - remaining.len();

    for (step, inst) in program.instructions.iter().enumerate() {
        let a = regs[inst.a.index()].ok_or(VerifyError::UndefinedRegister {
            step,
            reg: inst.a.raw(),
        })?;
        let b = regs[inst.b.index()].ok_or(VerifyError::UndefinedRegister {
            step,
            reg: inst.b.raw(),
        })?;
        let result = checked_apply(inst.op, a, b, puzzle.value_limit).ok_or(
            VerifyError::IllegalArithmetic {
                step,
                op: inst.op,
                a,
                b,
                limit: puzzle.value_limit,
            },
        )?;
        if regs[inst.dst.index()].is_none() {
            defined_count += 1;
            if defined_count > max_defined {
                max_defined = defined_count;
            }
        }
        regs[inst.dst.index()] = Some(result);
        remaining.remove(&result);
    }

    if !remaining.is_empty() {
        let mut missing: Vec<u64> = remaining.into_iter().collect();
        missing.sort_unstable();
        return Err(VerifyError::UncoveredTargets(missing));
    }

    Ok(VerifyStats {
        instructions: program.len(),
        cell_bytes,
        covered_at_start,
        max_defined_regs: max_defined,
    })
}

/// Validates every node and target in a topological [`ValueDag`] against `puzzle`.
pub fn verify_dag(puzzle: &Puzzle, dag: &ValueDag) -> Result<(), VerifyError> {
    puzzle.validate_spec()?;

    let mut computed: HashSet<u64> = puzzle.starting_values.iter().copied().collect();
    let mut seen_root_regs = 0u64;
    for (idx, node) in dag.nodes.iter().enumerate() {
        match node.kind {
            NodeKind::Root { reg } => {
                if puzzle.starting_values.get(reg.index()).copied() != Some(node.val) {
                    return Err(VerifyError::InvalidDagRoot {
                        node: idx as u32,
                        reg: reg.raw(),
                    });
                }
                let bit = 1u64 << reg.index();
                if (seen_root_regs & bit) != 0 {
                    return Err(VerifyError::InvalidDagRoot {
                        node: idx as u32,
                        reg: reg.raw(),
                    });
                }
                seen_root_regs |= bit;
            }
            NodeKind::Op { op, left, right } => {
                if left.index() >= idx {
                    return Err(VerifyError::NonTopologicalDag {
                        node: idx as u32,
                        operand: left.0,
                    });
                }
                if right.index() >= idx {
                    return Err(VerifyError::NonTopologicalDag {
                        node: idx as u32,
                        operand: right.0,
                    });
                }
                let lv = dag.nodes[left.index()].val;
                let rv = dag.nodes[right.index()].val;
                let actual = checked_apply(op, lv, rv, puzzle.value_limit);
                if actual != Some(node.val) {
                    return Err(VerifyError::DagValueMismatch {
                        node: idx as u32,
                        expected: node.val,
                        actual,
                    });
                }
                computed.insert(node.val);
            }
        }
    }

    let mut missing = Vec::new();
    for &t in &puzzle.targets {
        if !computed.contains(&t) {
            missing.push(t);
        }
    }
    if !missing.is_empty() {
        missing.sort_unstable();
        missing.dedup();
        return Err(VerifyError::UncoveredTargets(missing));
    }

    Ok(())
}

/// Lifts a valid linear register program into an uncanonicalized SSA [`ValueDag`].
///
/// Sets `multi_instance = true` whenever any integer value is produced more than once
/// so callers running guarded canonicalization preserve any necessary register splits.
pub fn lift_program_to_dag(
    puzzle: &Puzzle,
    program: &LinearProgram,
) -> Result<ValueDag, VerifyError> {
    puzzle.validate_spec()?;
    if program.len() > MAX_INSTRUCTIONS {
        return Err(VerifyError::TooManyInstructions {
            len: program.len(),
            limit: MAX_INSTRUCTIONS,
        });
    }
    let cell_bytes = program.compact_json_len();
    if cell_bytes > MAX_CELL_BYTES {
        return Err(VerifyError::CellBytesExceeded {
            bytes: cell_bytes,
            limit: MAX_CELL_BYTES,
        });
    }

    let mut dag = ValueDag::new();
    let mut reg_val: [Option<u64>; MAX_REGS] = [None; MAX_REGS];
    let mut reg_node: [Option<NodeId>; MAX_REGS] = [None; MAX_REGS];
    let mut val_root: hashbrown::HashMap<u64, NodeId> = hashbrown::HashMap::new();
    let mut remaining: HashSet<u64> = puzzle.targets.iter().copied().collect();

    for (idx, &val) in puzzle.starting_values.iter().enumerate() {
        reg_val[idx] = Some(val);
        remaining.remove(&val);
        let root_id = if let Some(&existing) = val_root.get(&val) {
            existing
        } else {
            let reg_idx = u8::try_from(idx).map_err(|_| {
                VerifyError::RegisterOutOfRange(i64::try_from(idx).unwrap_or(i64::MAX))
            })?;
            let reg = Reg::new(reg_idx)?;
            let id = dag.push_root(val, reg);
            val_root.insert(val, id);
            id
        };
        reg_node[idx] = Some(root_id);
    }

    let mut seen_computed = HashSet::new();
    let mut has_dup = false;

    for (step, inst) in program.instructions.iter().enumerate() {
        let a = reg_val[inst.a.index()].ok_or(VerifyError::UndefinedRegister {
            step,
            reg: inst.a.raw(),
        })?;
        let b = reg_val[inst.b.index()].ok_or(VerifyError::UndefinedRegister {
            step,
            reg: inst.b.raw(),
        })?;
        let na = reg_node[inst.a.index()].ok_or(VerifyError::UndefinedRegister {
            step,
            reg: inst.a.raw(),
        })?;
        let nb = reg_node[inst.b.index()].ok_or(VerifyError::UndefinedRegister {
            step,
            reg: inst.b.raw(),
        })?;
        let res = checked_apply(inst.op, a, b, puzzle.value_limit).ok_or(
            VerifyError::IllegalArithmetic {
                step,
                op: inst.op,
                a,
                b,
                limit: puzzle.value_limit,
            },
        )?;
        if !seen_computed.insert(res) || val_root.contains_key(&res) {
            has_dup = true;
        }
        remaining.remove(&res);
        let id = dag.push_op(res, inst.op, na, nb);
        reg_val[inst.dst.index()] = Some(res);
        reg_node[inst.dst.index()] = Some(id);
    }

    if !remaining.is_empty() {
        let mut missing: Vec<u64> = remaining.into_iter().collect();
        missing.sort_unstable();
        return Err(VerifyError::UncoveredTargets(missing));
    }

    dag.recompute_hashes();
    dag.multi_instance = has_dup;
    Ok(dag)
}
