"""SNA Final - Question 1 (Higgs Twitter).  Run from this folder:  uv run python q1.py
Seed selection (CELF) and the expected-spread simulations use the netmax library (Bloise and Gugliotta, version 1.0.1)."""
import logging
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from netmax import influence_maximization as nim
from netmax.agent import Agent
from netmax.algorithms.simulation_based.celf import CELF
from netmax.influence_probabilities.influence_probability import InfluenceProbability

logging.basicConfig(level=logging.WARNING)  # netmax would otherwise switch on debug logging
STUDENT_ID = 1504  # last four digits
HOUR = 3600
SHIFT = 2 * HOUR  # the file's timestamps run 2 h behind UTC (evidence in conventions); load() adds SHIFT
T0 = 1341144000 + (STUDENT_ID % 12) * HOUR  # 1 July 2012 12:00 UTC + (s mod 12) hours
TRAIN = (T0, T0 + 48 * HOUR)
TEST = (T0 + 48 * HOUR, T0 + 96 * HOUR)


# ------------------------------- data -------------------------------
def load():
    """Retweets as rows (a retweeted b at time t, t in UTC); follower edges as rows (v follows u), so influence flows u -> v."""
    act = pd.read_csv("data/higgs-activity_time.txt.gz", sep=" ", names=["a", "b", "t", "kind"])
    act["t"] += SHIFT  # file clock -> UTC
    fol = pd.read_csv("higgs-follower-graph-rt.edgelist", sep=" ", names=["v", "u"])
    return act[act.kind == "RT"], fol


def window(rt, w):
    return rt[(rt.t >= w[0]) & (rt.t < w[1])]


def conventions(rt, fol):
    """Evidence for the three readings of the data: who retweets whom, who follows whom, and the clock."""
    pairs = rt[["a", "b"]].drop_duplicates()
    a_follows_b = len(pairs.merge(fol, left_on=["a", "b"], right_on=["v", "u"]))
    b_follows_a = len(pairs.merge(fol, left_on=["b", "a"], right_on=["v", "u"]))
    clock = pd.to_datetime(rt.t - SHIFT, unit="s", utc=True)  # the clock as stored in the file
    print("SETUP")
    print(pd.Series({
        "distinct a": rt.a.nunique(),
        "busiest a": rt.a.value_counts().max(),
        "distinct b": rt.b.nunique(),
        "busiest b": rt.b.value_counts().max(),
        "busiest v in the follower file": fol.v.value_counts().max(),
        "busiest u in the follower file": fol.u.value_counts().max(),
        "distinct retweet pairs (a, b)": len(pairs),
        "% of them where a follows b": round(100 * a_follows_b / len(pairs), 1),
        "% of them where b follows a": round(100 * b_follows_a / len(pairs), 1),
        "first retweet, file clock": clock.min(),
        "last retweet, file clock": clock.max(),
        "busiest minute, file clock": clock.dt.floor("min").value_counts().idxmax(),
    }, dtype=object).to_string())
    print("retweets per 10 minutes on 4 July, file clock (UTC is 2 hours later):")
    print(clock.dt.floor("10min").value_counts().sort_index()["2012-07-04 04:20":"2012-07-04 06:00"].to_string())


def adoptions(rt):
    """One row per (user, item, t, n). There are no tweet ids, so an item is 'the content of author b':
    a user adopts it at their first retweet of b (n = how many times they retweeted b),
    and b adopts it 1 s before b is first retweeted."""
    first = rt.groupby(["a", "b"]).t.agg(["min", "size"]).reset_index().set_axis(["user", "item", "t", "n"], axis=1)
    own = rt.groupby("b", as_index=False).t.min().set_axis(["item", "t"], axis=1)
    return pd.concat([first, own.assign(user=own.item, t=own.t - 1, n=1)], ignore_index=True)


def propagations(ad, fol):
    """One row per (u, v, item): v follows u and adopted the item strictly after u did."""
    ad = ad[["user", "item", "t"]]
    x = ad.set_axis(["u", "item", "tu"], axis=1).merge(fol, on="u")
    x = x.merge(ad.set_axis(["v", "item", "tv"], axis=1), on=["v", "item"])
    # Goyal Definition 1 (action propagation): v follows u and adopted the item after u did
    x = x[x.tu < x.tv]
    # delay = t_v - t_u (Goyal's Delta t); rivals = d, the followees of v who adopted the item before v
    # (the sum in the denominator of Goyal eq. 8)
    return x.assign(delay=x.tv - x.tu, rivals=x.groupby(["v", "item"]).u.transform("size"))


# ------------------------- part 1: estimators -------------------------
def goyal(prop, A):
    """Goyal et al. (2010) static models on edges with a propagation: Bernoulli = A_u2v / A_u, and the
    partial-credit version where each adoption is split equally among the earlier-adopting followees."""
    # pc = 1 / rivals: Goyal eq. 8, equal shares of the credit; n = number of propagations u -> v (Goyal's A_v2u)
    g = prop.assign(pc=1 / prop.rivals).groupby(["u", "v"]).agg(n=("pc", "size"), pc=("pc", "sum")).reset_index()
    g["A"] = g.u.map(A)
    # bernoulli: Goyal eq. 6, p = A_u2v / A_u; partial: Goyal eq. 9, p = (sum of credit) / A_u
    return g.assign(bernoulli=g.n / g.A, partial=g.pc / g.A)


def follow_up_rate(prop, ad):
    """The follow-up rate r. Among edges where u was the only candidate for v's adoption of u's first item
    (one clear success in one chance): the credit u received from v per item u adopted afterwards."""
    order = ad.sort_values("t").assign(k=lambda d: d.groupby("user").cumcount())
    p = prop.merge(order.rename(columns={"user": "u"})[["u", "item", "k"]], on=["u", "item"])
    e = p[(p.k == 0) & (p.rivals == 1)][["u", "v"]]
    later_items = e.u.map(ad.groupby("user").size()) - 1
    # r = credit received on u's later items / number of u's later items (not in Goyal)
    return p[p.k > 0].merge(e, on=["u", "v"]).credit.sum() / later_items.sum()


def learn(ad, fol):
    """Our estimator p(u,v) = (C_uv + E_uv + alpha * pbar) / (A_u + E_uv + alpha) for every follower edge.
    C_uv: credit, split among the earlier-adopting followees with weight halving every `half` seconds
          (half = median delay from a followee's retweet to the follower's, when that followee is the only candidate).
    A_u : number of items u adopted (the chances v had).  pbar: pooled credit per chance.
    E_uv: retweets of u by v beyond the first; each shows one more tweet of u that v took up,
          so it counts as one more success in one more chance.
    alpha: shrinkage strength, set so that one credit in one chance gets the observed follow-up rate r."""
    # Goyal writes p_{v,u} for v influencing u; here p(u, v) is u influencing its follower v, so Goyal's v is our u.
    # A_u = number of items u adopted: Goyal's A_v (Section 3), the denominator of eqs. 6 and 9
    A = ad.groupby("user").size()
    # every propagation u -> v of an item (Goyal Definition 1)
    prop = propagations(ad, fol)
    # half-life: Goyal uses tau * ln(2) (Section 6.3), with tau the mean delay of eq. 4. For exponential delays the
    # median equals tau * ln(2); I take the median over all single-candidate propagations instead of one tau per edge
    half = prop[(prop.rivals == 1) & (prop.u != prop.item)].delay.median()
    # recency weight 0.5^(delay / half) = exp(-delay / tau): the exponential decay of Goyal eq. 11
    w = 0.5 ** (prop.delay / half)
    # u's credit for v's adoption: Goyal eq. 8, with shares proportional to w instead of equal shares 1 / d
    prop["credit"] = w / w.groupby([prop.v, prop.item]).transform("sum")
    # p_bar = (sum of C_uv) / (sum of A_u) over all follower edges: eq. 9 pooled over the whole graph (not in Goyal)
    pbar = prop.credit.sum() / A.reindex(fol.u).sum()
    # follow-up rate r (not in Goyal)
    r = follow_up_rate(prop, ad)
    # prior strength alpha, chosen so that an edge with one credit in one chance gets p = r (not in Goyal)
    alpha = (1 - r) / (r - pbar)
    # C_uv = sum over items of u's credit from v: the numerator of Goyal eq. 9
    C = prop.groupby(["u", "v"], as_index=False).credit.sum().rename(columns={"credit": "C"})
    # E_uv = repeat retweets of u by v (not in Goyal et al.: their action log has one row per user and action)
    E = ad.rename(columns={"user": "v", "item": "u"}).assign(E=ad.n - 1)[["u", "v", "E"]]
    edges = fol.merge(C, how="left", on=["u", "v"]).merge(E, how="left", on=["u", "v"]).fillna(0.0)
    # A_u on every follower edge, 0 when u adopted nothing
    edges["A"] = edges.u.map(A).fillna(0)
    # Goyal eq. 9 (C_uv / A_u) with E_uv added to both counts and alpha chances at rate p_bar added to every edge:
    # the posterior mean under a Beta prior. With E_uv = 0, alpha = 0 and equal shares it is exactly eq. 9
    edges["p"] = (edges.C + edges.E + alpha * pbar) / (edges.A + edges.E + alpha)
    return edges, prop, dict(half_life_s=half, pbar=pbar, follow_up_rate=r, alpha=alpha)


COLOURS = ["tab:blue", "tab:orange", "tab:green", "gold"]


def histogram(edges, g):
    """Left: learned p of all follower edges, one outline per group of edges.
    Right: the edges on which u received credit, learned p against Goyal's Bernoulli value on the same edges.
    Dashed and dotted lines: the uniform p of Kempe et al. and Chen et al."""
    bins = np.logspace(-2.4, 0, 49)
    groups = [(r"u adopted nothing in W_train ($p = \bar p$)", edges.A == 0),
              ("u adopted items, no credit from v", (edges.A > 0) & (edges.C == 0)),
              ("u received credit from v", edges.C > 0)]
    credited = edges[edges.C > 0].merge(g[["u", "v", "bernoulli"]], on=["u", "v"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
    for (name, m), colour in zip(groups, COLOURS):
        ax[0].hist(edges.p[m], bins, histtype="step", lw=2, color=colour, label="%s: %d edges" % (name, m.sum()))
    ax[1].hist(credited.p, bins, histtype="step", lw=2, color=COLOURS[2], label="learned p")
    ax[1].hist(credited.bernoulli, bins, histtype="step", lw=2, color=COLOURS[3], label="Goyal Bernoulli")
    titles = ["All %d follower edges" % len(edges), "The %d edges on which u received credit" % len(credited)]
    for a, title in zip(ax, titles):
        a.axvline(0.01, color="black", ls="--", lw=1, label="Kempe / Chen: p = 0.01")
        a.axvline(0.1, color="black", ls=":", lw=1, label="Kempe: p = 0.1")
        a.set(xscale="log", yscale="log", xlabel="influence probability p(u, v)", title=title)
        a.legend(fontsize=8)
    ax[0].set_ylabel("number of edges")
    fig.tight_layout()
    fig.savefig("q1_part1_histogram.png", dpi=130)


def top_edges(edges, ad_test, fol):
    """Top 10 learned edges with two checks that use nothing from the fit: is the follow mutual,
    and does an item pass from u to v again in the test window?"""
    e = edges[edges.A > 0]
    back = fol.rename(columns={"v": "u", "u": "v"}).assign(mutual=True)  # u follows v as well
    again = propagations(ad_test, e[["v", "u"]])[["u", "v"]].drop_duplicates().assign(again=True)
    e = e.merge(back, how="left", on=["u", "v"]).merge(again, how="left", on=["u", "v"])
    e[["mutual", "again"]] = e[["mutual", "again"]].notna()
    return e.nlargest(10, "p"), [100 * x.again.mean() for x in (e.nlargest(100, "p"), e[e.C > 0], e[e.C == 0])]


def part1(rt, fol):
    train = window(rt, TRAIN)
    ad = adoptions(train)
    edges, prop, par = learn(ad, fol)
    g = goyal(prop, ad.groupby("user").size())
    retweet_adoptions = len(ad) - train.b.nunique()
    candidates = prop.groupby(["v", "item"]).rivals.first()  # for each adoption with a candidate: how many candidates
    delay = prop[(prop.rivals == 1) & (prop.u != prop.item)].delay  # the delays the half-life is the median of
    silent = ~edges.v.isin(ad.user)  # followers who adopted nothing in W_train
    print("PART 1")
    print(pd.Series({
        "active users": ad.user.nunique(),
        "retweet adoptions": retweet_adoptions,
        "% with an earlier-adopting followee": round(100 * len(candidates) / retweet_adoptions, 1),
        "% of those with exactly one": round(100 * (candidates == 1).mean(), 1),
        "half-life = median delay (s)": round(par["half_life_s"]),
        "mean delay (s)": round(delay.mean()),
        "pbar": round(par["pbar"], 5),
        "follow-up rate r": round(par["follow_up_rate"], 4),
        "alpha": round(par["alpha"], 2),
        "edges with p > 0.1": (edges.p > 0.1).sum(),
        "edges with repeat retweets": (edges.E > 0).sum(),
        "repeat retweets on them": int(edges.E.sum()),
        "median C + E on credited edges": (edges.C + edges.E)[edges.C > 0].median(),
        "% of credited edges with one adoption by v": round(100 * (prop.groupby(["u", "v"]).size() == 1).mean(), 1),
        "% of chances given to silent followers": round(100 * edges.A[silent].sum() / edges.A.sum(), 1),
        "pbar without silent followers": round(prop.credit.sum() / edges.A[~silent].sum(), 4),
        "% of Goyal p = 1 edges from one item of u": round(100 * (g[g.bernoulli == 1].A == 1).mean(), 1),
    }, dtype=object).to_string())
    comparison = pd.DataFrame({
        "edges with p > 0": [len(g), len(g), (edges.p > 0).sum()],
        "edges with p = 1": [(g.bernoulli == 1).sum(), (g.partial == 1).sum(), (edges.p == 1).sum()],
        "largest p": [g.bernoulli.max(), g.partial.max(), edges.p.max()],
    }, index=["Goyal Bernoulli", "Goyal partial credit", "ours"])
    comparison["% with p = 1"] = 100 * comparison["edges with p = 1"] / comparison["edges with p > 0"]
    print(comparison.round(3).to_string())
    group = np.select([edges.C > 0, edges.A > 0], ["u received credit from v", "u adopted, no credit from v"],
                      "u adopted nothing")
    print(edges.groupby(group).p.agg(["count", "min", "median", "max"]).round(5).to_string())
    histogram(edges, g)
    top, rates = top_edges(edges, adoptions(window(rt, TEST)), fol)
    print("top 10 edges (u -> v):")
    print(top[["u", "v", "A", "C", "E", "p", "mutual", "again"]].round(3).to_string(index=False))
    print("%% of edges on which an item passes again in W_test: top 100 %.1f, credited %.1f, u active without credit %.2f"
          % tuple(rates))
    return edges


# ------------------ part 2: seed selection and validation ------------------
class Learned(InfluenceProbability):
    """Hands the learned p(u, v) of part 1 to netmax. netmax renumbers the nodes, so p travels on the edge as 'learned_p'.
    update_probability and restore_probability stay empty: the probabilities do not change during a cascade."""
    name = "learned"

    def get_probability(self, graph, u, v):
        return graph[u][v]["learned_p"]


def netmax_graph(u, v, p):
    g = nx.DiGraph()
    g.add_weighted_edges_from(zip(np.asarray(u).tolist(), np.asarray(v).tolist(), np.asarray(p).tolist()), weight="learned_p")
    return g


class CandidateCELF(CELF):
    """netmax's CELF with the candidate seeds limited to graph.graph["candidates"]. Only the first round changes:
    it evaluates the candidates instead of every node; the later rounds re-evaluate only nodes in the queue."""
    name = "celf_candidates"

    def __first_monte_carlo__(self, graph, agents_copy):
        queue, agent = self.queues[self.curr_agent_id], agents_copy[self.curr_agent_id]
        for u in graph.graph["candidates"]:
            agent.seed.append(u)
            queue[u] = -nim.simulation(graph=graph, diff_model=self.diff_model, agents=agents_copy, r=self.r)[agent.name]
            agent.seed.pop()


def celf_netmax(sub, candidates, k, runs=100):
    """Strategy (i): netmax's CELF (Kempe et al.'s greedy algorithm with lazy evaluation) on the selection subgraph,
    with the learned p and `runs` Monte Carlo runs per evaluation, among the candidate seeds given."""
    random.seed(0)
    im = nim.InfluenceMaximization(input_graph=netmax_graph(sub.u, sub.v, sub.p), agents={"A": k}, alg=CandidateCELF,
                                   diff_model="ic", inf_prob=Learned, r=runs)
    im.graph.graph["candidates"] = [im.mapping[c] for c in candidates if c in im.mapping]  # netmax renumbers the nodes
    return im.run()[0]["A"]


WORKERS = 2   # each worker holds its own netmax copy of the 6.5M-edge graph (about 2.5-4 GB of memory)
CHUNK = 100   # simulation runs per task


def init_worker(path):
    """Build the evaluation graph once per worker process."""
    global WORKER_IM
    arrays = np.load(path)
    WORKER_IM = nim.InfluenceMaximization(input_graph=netmax_graph(arrays["u"], arrays["v"], arrays["p"]),
                                          agents={"A": 1}, alg="celf", diff_model="ic", inf_prob=Learned, r=1)


def run_chunk(task):
    """CHUNK independent-cascade runs of netmax from one seed set; returns the spreads with the seeds excluded."""
    index, seeds, chunk = task
    im = WORKER_IM
    agent = Agent("A", len(seeds), 0)
    agent.seed = [im.mapping[s] for s in seeds if s in im.mapping]
    im.diff_model.sim_graph = None  # netmax keeps every edge a cascade touches; start each chunk empty to bound memory
    random.seed(1000 * index + chunk)  # fixed per chunk, so the result does not depend on which worker runs it
    t = time.time()
    sizes = [len(im.diff_model.activate(im.graph, [agent])["A"]) - len(agent.seed) for _ in range(CHUNK)]
    return index, sizes, time.time() - t


def expected_spreads(edges, seed_sets, runs=1000):
    """netmax's simulation on all follower edges with the learned p, `runs` runs per seed set, split over worker processes.
    Returns (mean, half-width of the 95% interval, seconds of simulation on one core) for each seed set."""
    sizes, seconds = defaultdict(list), defaultdict(float)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "graph.npz")
        np.savez(path, u=edges.u.values, v=edges.v.values, p=edges.p.values)
        tasks = [(i, seeds, c) for i, seeds in enumerate(seed_sets) for c in range(runs // CHUNK)]
        with mp.get_context("spawn").Pool(WORKERS, initializer=init_worker, initargs=(path,)) as pool:
            for done, (i, x, sec) in enumerate(pool.imap_unordered(run_chunk, tasks), 1):
                sizes[i] += x
                seconds[i] += sec
                print("\r  expected spread: %d of %d chunks of %d runs done" % (done, len(tasks), CHUNK), end="", file=sys.stderr, flush=True)
    return [(np.mean(sizes[i]), 1.96 * np.std(sizes[i], ddof=1) / np.sqrt(len(sizes[i])), seconds[i])
            for i in range(len(seed_sets))]


def joins(test, seeds):
    """Exam rule: going through the test retweets in time order, a user joins when they retweet someone already in.
    Returns one row per join (v joined by retweeting u); the observed spread is the number of rows."""
    inside, rows = set(seeds), []
    for a, b in zip(test.a.values, test.b.values):
        if b in inside and a not in inside:
            inside.add(a)
            rows.append((a, b))
    return pd.DataFrame(rows, columns=["v", "u"])


def part2(rt, edges):
    train, test = window(rt, TRAIN), window(rt, TEST).sort_values("t", kind="stable")
    active = np.union1d(train.a, train.b)
    retweeted = train.groupby("b").size().sort_values(ascending=False, kind="stable")
    t = time.time()
    out = edges[edges.u.isin(active)]  # follower edges out of the users active in training
    t_out = time.time() - t
    sub = out[out.v.isin(active)]  # selection subgraph: the follower edges between users active in W_train
    strategies = {
        "greedy (CELF)": lambda k: celf_netmax(sub, retweeted.index[:500].tolist(), k),
        "most retweeted": lambda k: retweeted.index[:k].tolist(),
        "expected audience": lambda k: out.groupby("u").p.sum().nlargest(k).index.tolist(),
    }
    rows = []
    for k in (10, 50):
        for name, pick in strategies.items():
            t = time.time()
            seeds = [int(s) for s in pick(k)]
            rows.append(dict(strategy=name, k=k, seeds=seeds, select_s=time.time() - t + t_out * (name != "most retweeted")))
    for r, (mean, ci, sec) in zip(rows, expected_spreads(edges, [r["seeds"] for r in rows])):
        r.update(expected=mean, ci95=ci, observed=len(joins(test, r["seeds"])),
                 seeds_retweeted=len(set(r["seeds"]) & set(test.b)), simulate_s=sec)
    table = pd.DataFrame(rows)[["strategy", "k", "expected", "ci95", "observed", "seeds_retweeted", "select_s", "simulate_s", "seeds"]]
    print("PART 2")
    print(table.drop(columns="seeds").round(2).to_string(index=False))
    for r in table[table.k == 10].itertuples():
        print(r.strategy, "k=10 seeds:", r.seeds)
    plt.figure(figsize=(5.5, 5))
    for r in table.itertuples():  # one colour per strategy, circle for k = 10 and square for k = 50
        marker = "o" if r.k == 10 else "s"
        plt.errorbar(r.expected, r.observed, xerr=r.ci95, fmt=marker, color="C%d" % (r.Index % 3),
                     label="%s, k = %d" % (r.strategy, r.k))
    lim = [table.expected.min() / 2, table.observed.max() * 2]
    plt.plot(lim, lim, "k--", label="expected = observed")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("expected spread (independent cascade, learned p)")
    plt.ylabel("observed spread in the test window")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("q1_part2_expected_vs_observed.png", dpi=130)
    return table


# -------------------- part 3: what does the model miss? --------------------
def coadoptions(ad, fol):
    """Pairs (i, j) of adoption rows of the same item where the adopter of row j follows the adopter of row i."""
    a = ad[["user", "item"]].reset_index()
    x = a.set_axis(["i", "u", "item"], axis=1).merge(fol, on="u")
    x = x.merge(a.set_axis(["j", "v", "item"], axis=1), on=["v", "item"])
    return x.i.values, x.j.values


def exposed(t, i, j):
    """For every adoption row: does the adopter follow someone who adopted the same item earlier?"""
    out = np.zeros(len(t), bool)
    out[j[t[i] < t[j]]] = True
    return out


def shuffled_times(ad, rng, band=0):
    """Null: within every item the retweeters swap their adoption times at random; the author stays first.
    Who adopted what is kept (shared interests), only the order (influence) is destroyed.
    With `band`, times are swapped only among retweeters of the same item and the same band."""
    t, rows = ad.t.values.copy(), np.flatnonzero(ad.user != ad.item)
    group = (ad.item.values * 64 + band)[rows]
    t[rows[np.argsort(group, kind="stable")]] = t[rows[np.lexsort((rng.random(len(rows)), group))]]
    return t


def exposure_test(rt, fol):
    """The timestamp test on one window. Returns its numbers, the adoptions with their status, and the credit per chance."""
    ad = adoptions(rt)
    i, j = coadoptions(ad, fol)
    t, own, retweets = ad.t.values, (ad.user == ad.item).values, (ad.user != ad.item).values
    seen, author = exposed(t, i, j), exposed(t, i[own[i]], j[own[i]])  # a followed earlier adopter; the author is one
    movable = retweets & ~author & np.isin(np.arange(len(t)), j)  # follows another retweeter only: the order matters
    band = np.log2(ad.user.map(fol.groupby("u").size()).fillna(0).values + 1).astype(int)  # follower count, doubling
    rng = np.random.default_rng(0)
    null = np.array([exposed(shuffled_times(ad, rng), i, j) for _ in range(100)])
    banded = np.mean([exposed(shuffled_times(ad, rng, band), i, j)[retweets].mean() for _ in range(100)])
    share, base = seen[retweets].mean(), null[:, retweets].mean(1)
    numbers = {
        "retweet adoptions": retweets.sum(),
        "% follow the author": 100 * author[retweets].mean(),
        "% follow only an earlier retweeter": 100 * (share - author[retweets].mean()),
        "% consistent with exposure": 100 * share,
        "% no followed earlier adopter": 100 * (1 - share),
        "% null (times shuffled within item)": 100 * base.mean(),
        "  sd of the 100 shuffles": 100 * base.std(ddof=1),
        "  largest of the 100 shuffles": 100 * base.max(),
        "excess over the null (points)": 100 * (share - base.mean()),
        "% null within follower-count band": 100 * banded,
        "% where the order can matter": 100 * movable.sum() / retweets.sum(),
        "  % of those with a followed retweeter earlier": 100 * seen[movable].mean(),
        "  the same under the null": 100 * null[:, movable].mean(),
    }
    return numbers, ad.assign(seen=seen), share * retweets.sum() / ad.groupby("user").size().reindex(fol.u).sum()


def part3(rt, edges, table):
    fol = edges[["v", "u"]]
    train, test = window(rt, TRAIN), window(rt, TEST).sort_values("t", kind="stable")
    train_numbers, _, rate_train = exposure_test(train, fol)
    test_numbers, ad, rate_test = exposure_test(test, fol)
    print("PART 3")
    print(pd.DataFrame({"W_train": train_numbers, "W_test": test_numbers}).round(2).to_string())
    print("pbar (credit per chance): %.4f in W_train, %.4f in W_test" % (rate_train, rate_test))
    rows = []
    for r in table.itertuples():
        jn = joins(test, r.seeds)
        status = jn.merge(fol.assign(edge=True), how="left", on=["v", "u"]).merge(ad, left_on=["v", "u"], right_on=["user", "item"])
        mine = edges[edges.u.isin(r.seeds)]  # the follower edges of the seeds
        took = [len(mine.merge(w[["a", "b"]].drop_duplicates(), left_on=["v", "u"], right_on=["a", "b"])) / len(mine)
                for w in (train, test)]
        rows.append({"strategy": r.strategy, "k": r.k, "observed / expected": len(jn) / r.expected,
                     "% joins following the user retweeted": 100 * status.edge.notna().mean(),
                     "% only an earlier retweeter": 100 * (status.seen & status.edge.isna()).mean(),
                     "% neither": 100 * (~status.seen).mean(),
                     "% followers who retweeted the seed, W_train": 100 * took[0],
                     "% in W_test": 100 * took[1],
                     "mean learned p": mine.p.mean()})
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main():
    rt, fol = load()
    conventions(rt, fol)
    edges = part1(rt, fol)
    table = part2(rt, edges)
    part3(rt, edges, table)


if __name__ == "__main__":
    main()
