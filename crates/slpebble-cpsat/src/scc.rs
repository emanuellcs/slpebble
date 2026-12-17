//! Iterative Tarjan SCC decomposition and active-subgraph cycle extraction.

use std::collections::VecDeque;

use smallvec::SmallVec;

struct Frame {
    node: usize,
    edge_idx: usize,
}

/// Computes strongly connected components of a directed graph iteratively in topological sink-first order.
#[must_use]
pub fn tarjan_sccs(num_nodes: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut index = 0usize;
    let mut indices = vec![usize::MAX; num_nodes];
    let mut lowlink = vec![0usize; num_nodes];
    let mut on_stack = vec![false; num_nodes];
    let mut scc_stack: Vec<usize> = Vec::with_capacity(64);
    let mut call_stack: Vec<Frame> = Vec::with_capacity(64);
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    for start in 0..num_nodes {
        if indices[start] != usize::MAX {
            continue;
        }
        indices[start] = index;
        lowlink[start] = index;
        index += 1;
        on_stack[start] = true;
        scc_stack.push(start);
        call_stack.push(Frame {
            node: start,
            edge_idx: 0,
        });

        while let Some(top) = call_stack.last_mut() {
            let v = top.node;
            if top.edge_idx < adj[v].len() {
                let w = adj[v][top.edge_idx];
                top.edge_idx += 1;
                if indices[w] == usize::MAX {
                    indices[w] = index;
                    lowlink[w] = index;
                    index += 1;
                    on_stack[w] = true;
                    scc_stack.push(w);
                    call_stack.push(Frame {
                        node: w,
                        edge_idx: 0,
                    });
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w]);
                }
            } else {
                let finished = v;
                let low_finished = lowlink[finished];
                if low_finished == indices[finished] {
                    let mut comp = Vec::new();
                    while let Some(w) = scc_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == finished {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
                call_stack.pop();
                if let Some(parent) = call_stack.last() {
                    let p = parent.node;
                    lowlink[p] = lowlink[p].min(low_finished);
                }
            }
        }
    }

    sccs
}

/// Validates acyclicity of the active selected subgraph, returning either a valid topological order
/// or disjoint elementary cycles `K_cyc` for lazy external-support cutting.
pub fn topo_or_cycles(
    num_nodes: usize,
    is_active: &[bool],
    preds: &[SmallVec<[usize; 2]>],
) -> Result<Vec<usize>, Vec<Vec<usize>>> {
    let mut active_count = 0usize;
    let mut in_deg = vec![0usize; num_nodes];
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
    let mut queue = VecDeque::new();

    for v in 0..num_nodes {
        if !is_active[v] {
            continue;
        }
        active_count += 1;
        for &u in &preds[v] {
            if is_active[u] {
                in_deg[v] += 1;
                consumers[u].push(v);
            }
        }
        if in_deg[v] == 0 {
            queue.push_back(v);
        }
    }

    let mut order = Vec::with_capacity(active_count);
    let mut emitted = vec![false; num_nodes];
    while let Some(u) = queue.pop_front() {
        emitted[u] = true;
        order.push(u);
        for &v in &consumers[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    if order.len() == active_count {
        return Ok(order);
    }

    // Extract elementary directed cycles along `v <- u` (follow `preds` backwards until repetition).
    let mut cycles: Vec<Vec<usize>> = Vec::new();
    let mut covered_in_cycle = vec![false; num_nodes];
    let mut path_pos = vec![usize::MAX; num_nodes];
    let mut path: Vec<usize> = Vec::with_capacity(32);

    for start in 0..num_nodes {
        if !is_active[start] || emitted[start] || covered_in_cycle[start] {
            continue;
        }
        path.clear();
        let mut cur = start;
        loop {
            if path_pos[cur] != usize::MAX {
                let cyc = path[path_pos[cur]..].to_vec();
                for &x in &cyc {
                    covered_in_cycle[x] = true;
                }
                cycles.push(cyc);
                break;
            }
            if emitted[cur] || covered_in_cycle[cur] {
                break;
            }
            path_pos[cur] = path.len();
            path.push(cur);

            let Some(&next) = preds[cur].iter().find(|&&u| is_active[u] && !emitted[u]) else {
                break;
            };
            cur = next;
        }
        for &x in &path {
            path_pos[x] = usize::MAX;
        }
    }

    Err(cycles)
}
