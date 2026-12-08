// moteur.js – 5R3C chain v3 + radiative window coupling (chaine_5R3C_tabula_fen), ported from Python.
// One neural network per TABULA construction period. Works in the browser (window.Moteur) and in node (module.exports).
(function (racine) {
  "use strict";
  const ENTREES = ["T_ext", "T_sol", "Q_op", "Q_sol", "Q_hc", "Q_conv", "Q_rad"];
  const IX = Object.fromEntries(ENTREES.map((n, i) => [n, i]));
  const ALPHA_FEN = 0.452, TAU_REF = 0.363;

  // ───────────────────────── neural network ─────────────────────────
  function entrees(S, H, R, W, O) {
    const L = Math.sqrt(S * R), l = Math.sqrt(S / R), Am = 2 * (L + l) * H, o = O * Math.PI / 180;
    return [S, H, R, W, Math.sin(o), Math.cos(o), Math.log(S), L, l, Am * (1 - W), Am * W, S * H,
            Math.round(H / 3), (2 * S + Am) / (S * H), Am * W / S];
  }
  function predire(nn, S, H, R, W, O) {
    const x = entrees(S, H, R, W, O).map((v, i) => (v - nn.x_mean[i]) / nn.x_scale[i]);
    const act = nn.activation === "tanh" ? Math.tanh : (h) => Math.max(h, 0);
    const Y = nn.reseaux.map((couches) => {
      let h = x;
      couches.forEach(([Wk, bk], k) => {
        const o = bk.slice();
        for (let i = 0; i < h.length; i++) { const hi = h[i], row = Wk[i]; for (let j = 0; j < o.length; j++) o[j] += hi * row[j]; }
        h = k < couches.length - 1 ? o.map(act) : o;
      });
      return h.map((v, j) => v * nn.y_scale[j] + nn.y_mean[j]);
    });
    const n = Y.length, m = Y[0].map((_, j) => Y.reduce((s, y) => s + y[j], 0) / n);
    const sd = m.map((mj, j) => Math.sqrt(Y.reduce((s, y) => s + (y[j] - mj) ** 2, 0) / n));
    return { p: m.map((v) => 10 ** v), dispersion: sd.map((s) => 100 * (10 ** s - 1)) };
  }

  // ───────────────────────── building description (as theorie.parametres_theoriques) ─────────────────────────
  const FACADES = [["front", 180, "L"], ["back", 0, "L"], ["side1", 270, "l"], ["side2", 90, "l"]];
  function batiment(S, H, R, W, per) {
    const L = Math.sqrt(S * R), l = Math.sqrt(S / R), FF = per.FFRAME;
    const op = {}, vit = {}, az = {};
    let S_mur = 0, S_cadre = 0, A_fen = 0;
    for (const [f, a, c] of FACADES) {
      const cote = c === "L" ? L : l, Aw = cote * H * W, mur = cote * H - Aw;
      op[f] = mur + Aw * FF; vit[f] = Aw * (1 - FF); az[f] = a;
      S_mur += mur; S_cadre += Aw * FF; A_fen += Aw;
    }
    const nNiv = Math.max(0, Math.floor(H / 3 + 1e-9) - 1);
    const n = H / 3, ls = Math.log(S), ln = Math.log(n), lr = Math.log(R);
    const X = [1, ls, ln, lr * lr, W, W * W, ls * ln, W * ln, W * ls, (L + l) * H / S];
    const reg = (c) => Math.min(X.reduce((s, x, i) => s + x * c[i], 0), 1.0);
    return {
      S, H, R, W, L, l, op, vit, az, A_toit: S, A_pl: S, A_fen, A_vitrage: A_fen * (1 - FF),
      A_env_opaque: S_mur + S, A_env: S_mur + S + S_cadre, A_int_faces: 2 * S * nNiv + 2 * (L + l) * H,
      volume: S * H, C_air: 1.2 * S * H / 3.6, R_fen: 1 / (per.U_w * A_fen), Rse_env: 0.04 / (S_mur + S),
      g_sur_Tsol: per.g_sur_Tsol, tau_hem: per.tau_hem, s_m: reg(per.s_coef.s_m), s_f: reg(per.s_coef.s_f), surface_plancher: S * Math.round(H / 3)
    };
  }

  // ───────────────────────── model (as rc5r3c/modele.py) ─────────────────────────
  function modele(th, K) {
    const m = { th, R_fen: th.R_fen, V: th.volume, Rse: th.Rse_env };
    const A_env = th.A_env, A_pl = th.A_pl, A_int = th.A_int_faces, ab = K.ABS;
    const tot = A_env + A_pl + A_int;
    m.r_m = (A_env + A_int) / tot; m.r_pl = A_pl / tot;
    const we = A_env * ab, wp = A_pl * ab, wi = A_int * ab;
    m.f_m = (we + wi) / (we + wp + wi); m.f_pl = wp / (we + wp + wi);
    m.a_verre = Math.max(th.g_sur_Tsol - 1, 0);
    const sm = th.s_m, sf = th.s_f;
    // solar lost through the windows, applied BEFORE the Norton split so that the shares sum to 1
    // (as rc5r3c/modele.py of chaine_5R3C_tabula_bilan, 07/12)
    if (th.A_fen > 0) {
      // window absorptance seen from inside, MEASURED in TRNSYS (chaine_5R3C_tabula_phi, 08/12): 0.4531 + 0.1645 tau_hem
      const aop = th.A_env_opaque * ab + A_pl * ab + A_int * ab, af = 0.4531 + 0.1645 * th.tau_hem;
      m.phi = aop / (aop + af * th.A_fen);
      m.f_m *= m.phi; m.f_pl *= m.phi; m.a_verre += (1 - m.phi) * (ALPHA_FEN - TAU_REF) / af;   // pane absorption (0.089) to the air
    } else m.phi = 1;
    m.a_verre += (1 - sm) * m.f_m + (1 - sf) * m.f_pl;                // Norton (inside)
    m.f_m *= sm; m.f_pl *= sf;
    m.r_air = (1 - sm) * m.r_m + (1 - sf) * m.r_pl; m.r_m *= sm; m.r_pl *= sf;
    if (th.A_fen > 0) {
      // radiative coupling of the windows (star air / mass / slab / outside -> triangle)
      const Aw = th.A_fen, gf = 1 / th.R_fen, hc = K.H_C_FEN, hr = K.H_R_FEN;
      const Rg = Math.max(1 / gf - 1 / (Aw * (hc + hr)), 1e-6);
      const Am = th.A_env_opaque + A_int, wm = Am / (Am + A_pl), wpp = A_pl / (Am + A_pl);
      const G = { air: Aw * (hc + hr * ((1 - sm) * wm + (1 - sf) * wpp)), m: Aw * hr * sm * wm, p: Aw * hr * sf * wpp, ext: 1 / Rg };
      const St = G.air + G.m + G.p + G.ext, g = (i, j) => G[i] * G[j] / St;
      m.fen = { ae: g("air", "ext"), me: g("m", "ext"), pe: g("p", "ext"), am: g("air", "m"), ap: g("air", "p"), mp: g("m", "p") };
    } else { m.fen = null; }
    return m;
  }

  function matrices(m, p, Hve) {
    const [R1, R2, R3, R4, Cin, Cenv, Cpl] = p, g1 = 1 / R1, g2 = 1 / R2, g3 = 1 / R3, g4 = 1 / R4, gf = 1 / m.R_fen;
    const L = [[g1 + g3 + Hve + gf, -g1, -g3], [-g1, g1 + g2, 0], [-g3, 0, g3 + g4]];
    const F = [0, 1, 2].map(() => new Array(7).fill(0));
    F[0][IX.T_ext] = Hve + gf; F[0][IX.Q_sol] = m.a_verre; F[0][IX.Q_hc] = 1; F[0][IX.Q_conv] = 1; F[0][IX.Q_rad] = m.r_air;
    F[1][IX.T_ext] = g2; F[1][IX.Q_op] = m.Rse * g2; F[1][IX.Q_sol] = m.f_m; F[1][IX.Q_rad] = m.r_m;
    F[2][IX.T_sol] = g4; F[2][IX.Q_sol] = m.f_pl; F[2][IX.Q_rad] = m.r_pl;
    if (m.fen) {
      const f = m.fen;
      L[0][0] += -gf + f.ae + f.am + f.ap; L[0][1] -= f.am; L[0][2] -= f.ap;
      L[1][1] += f.me + f.am + f.mp; L[1][0] -= f.am; L[1][2] -= f.mp;
      L[2][2] += f.pe + f.ap + f.mp; L[2][0] -= f.ap; L[2][1] -= f.mp;
      F[0][IX.T_ext] += -gf + f.ae; F[1][IX.T_ext] += f.me; F[2][IX.T_ext] += f.pe;
    }
    const C = [Cin, Cenv, Cpl];
    return { A: L.map((r, i) => r.map((v) => -v / C[i])), B: F.map((r, i) => r.map((v) => v / C[i])) };
  }

  // matrix exponential (scaling and squaring + Taylor), small dense matrices
  function mul(a, b) {
    const n = a.length, k = b.length, mcol = b[0].length, c = Array.from({ length: n }, () => new Array(mcol).fill(0));
    for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) { const v = a[i][p]; if (v) for (let j = 0; j < mcol; j++) c[i][j] += v * b[p][j]; }
    return c;
  }
  function expm(X) {
    const n = X.length; let nrm = 0;
    for (const r of X) nrm = Math.max(nrm, r.reduce((s, v) => s + Math.abs(v), 0));
    const s = Math.max(0, Math.ceil(Math.log2(nrm / 0.25)));
    const Y = X.map((r) => r.map((v) => v / 2 ** s));
    let E = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
    let T = E.map((r) => r.slice());
    for (let k = 1; k <= 18; k++) { T = mul(T, Y).map((r) => r.map((v) => v / k)); E = E.map((r, i) => r.map((v, j) => v + T[i][j])); }
    for (let i = 0; i < s; i++) E = mul(E, E);
    return E;
  }
  function discretiser(m, p, ts, Hve) {
    const { A, B } = matrices(m, p, Hve), n = 3, k = 7, N = n + k;
    const X = Array.from({ length: N }, () => new Array(N).fill(0));
    for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) X[i][j] = A[i][j] * ts; for (let j = 0; j < k; j++) X[i][n + j] = B[i][j] * ts; }
    const E = expm(X);
    return { Ad: E.slice(0, n).map((r) => r.slice(0, n)), Bd: E.slice(0, n).map((r) => r.slice(n)) };
  }

  // ───────────────────────── inputs (as rc5r3c/entrees.py, weather-based solar « meteo2 ») ─────────────────────────
  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    let i = 1; while (xs[i] < x) i++;
    const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] + t * (ys[i] - ys[i - 1]);
  }
  function entreesModele(th, per, O, met, K) {
    const n = met.n, c = met.col, rad = Math.PI / 180, sig = K.SIGMA;
    const u = Array.from({ length: 7 }, () => new Float64Array(n));
    const tsol = per.tsol, tdif = tsol.ts_h * K.TAU_DIFFUS / TAU_REF;
    const fac = Object.keys(th.op), Qs = new Float64Array(n);
    const Aw = th.A_fen, sumOp = fac.reduce((s, f) => s + th.op[f], 0);
    const az = fac.map((f) => ((th.az[f] + O) % 360 + 360) % 360);
    const azi = az.map((a) => { const i = Math.floor(a / 45) % 8, t = (a - 45 * Math.floor(a / 45)) / 45; return [i, (i + 1) % 8, t]; });
    const Id = met.Id;
    for (let k = 0; k < n; k++) {
      const Te = c.T_ext[k] + 273.15, Tc = c.T_sky[k] + 273.15, hr = 4 * sig * ((Te + Tc) / 2) ** 3, ciel = K.EPS * hr * (Tc - Te);
      const Z = c.AZEN[k] * rad, A = c.AAZM[k] * rad, dni = c.DNI[k], sz = Math.sin(Z), up = Math.cos(Z) > 0;
      let Qm = 0, Qsol = 0;
      for (let j = 0; j < fac.length; j++) {
        const g = az[j] * rad, cc = up ? Math.max(Math.sin(Z) * Math.cos(A - g), 0) : 0, Ib = dni * cc;
        const [i0, i1, t] = azi[j], idf = Id[i0][k] * (1 - t) + Id[i1][k] * t;
        Qm += (Ib + idf) * th.op[fac[j]];
        const vg = th.vit[fac[j]];
        if (vg > 0) { const theta = Math.acos(Math.min(Math.max(cc, 0), 1)) / rad; Qsol += vg * (interp(theta, tsol.ang, tsol.ts) * Ib + tdif * idf); }
      }
      void sz;
      u[IX.T_ext][k] = Te; u[IX.T_sol][k] = K.T_SOL_C + 273.15;
      u[IX.Q_op][k] = c.I_h[k] * th.A_toit * K.ABS + ciel * th.A_toit + Qm * K.ABS + ciel * K.F_CIEL_MUR * sumOp;
      Qs[k] = Qsol;
      if (Aw > 0) { const Rse_w = 1 / (Aw * (K.H_EXT_FEN + hr)); u[IX.Q_conv][k] = ciel * 0.5 * Aw * Rse_w / th.R_fen; }
    }
    for (let k = 0; k < n; k++) u[IX.Q_sol][k] = Qs[Math.min(k + 1, n - 1)];      // decaler : TRNSYS prints the mean of the past step
    return u;
  }

  // ───────────────────────── set-point simulation (as Modele5R3C.simuler_consigne) ─────────────────────────
  // scen : consignes de l'utilisateur {occ, red, froid} (°C). Le profil TRNSYS vaut 20 (occupé) / 16 (réduit), froid 23.
  function simuler(m, p, u, met, K, scen) {
    const n = met.n, ts = met.ts, ih = IX.Q_hc, c = met.col;
    const sc = scen || { occ: 20, red: 16, froid: 23 };
    const cons = (v) => (v < -50 ? v : v > 18 ? sc.occ : sc.red);
    // présence choisie par l'utilisateur (Uint8Array, 1 = présent) : consigne et renouvellement d'air de présence
    const pres = sc.presence || null, achP = sc.ach_pres ?? 0.87, achA = sc.ach_abs ?? 0.37;
    const achk = (k) => (pres ? (pres[k] ? achP : achA) : c.ach[k]);
    const tsetk = (k) => (pres ? (pres[k] ? sc.occ : sc.red) : cons(c.Tset[k]));
    const lev = new Int32Array(n), niv = [], mats = [];
    for (let k = 0; k < n; k++) {
      const H = Math.round(K.RHO_C_AIR * m.V * achk(k) * 1e6) / 1e6;
      let i = niv.indexOf(H); if (i < 0) { niv.push(H); i = niv.length - 1; mats.push(discretiser(m, p, ts, H)); }
      lev[k] = i;
    }
    let z = [288.15, 288.15, 288.15];
    const T = new Float64Array(n), Q = new Float64Array(n), Tm = new Float64Array(n), Tf = new Float64Array(n), uk = new Array(7).fill(0);
    const ACH = new Float32Array(n), SH = new Float32Array(n), SC = new Float32Array(n);   // for export
    for (let k = 0; k < n; k++) {
      T[k] = z[0]; Tm[k] = z[1]; Tf[k] = z[2];
      const { Ad, Bd } = mats[lev[k]];
      for (let j = 0; j < 7; j++) uk[j] = j === ih ? 0 : u[j][k];
      const zf = [0, 1, 2].map((i) => Ad[i][0] * z[0] + Ad[i][1] * z[1] + Ad[i][2] * z[2] + Bd[i].reduce((s, b, j) => s + b * uk[j], 0));
      const kk = Math.min(k + 1, n - 1), Ts = tsetk(kk);
      ACH[k] = achk(k); SH[k] = Ts; SC[k] = c.Tcool[kk] < 90 ? sc.froid : c.Tcool[kk];
      if (Ts > -50 && zf[0] < Ts + 273.15) {
        const q = (Ts + 273.15 - zf[0]) / Bd[0][ih]; for (let i = 0; i < 3; i++) zf[i] += Bd[i][ih] * q; Q[k] = q;
      } else {
        const Tc = c.Tcool[kk] < 90 ? sc.froid : c.Tcool[kk];
        if (Tc < 90 && zf[0] > Tc + 273.15) { const q = (Tc + 273.15 - zf[0]) / Bd[0][ih]; for (let i = 0; i < 3; i++) zf[i] += Bd[i][ih] * q; Q[k] = q; }
      }
      z = zf;
    }
    return { T, Q, Tm, Tf, ACH, SH, SC };
  }

  // ───────────────────────── indicators ─────────────────────────
  const MOIS_H = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31].reduce((a, d, i) => (i ? a.concat(a[i - 1] + 24 * d) : [0]), []);
  function bilan(sim, met) {
    const ts = met.ts, n = met.n, t = met.t;
    let ch = 0, fr = 0; const mch = new Array(12).fill(0), mfr = new Array(12).fill(0);
    const k1 = Math.round(1 / ts); let pc = 0, pf = 0;
    for (let k = 0; k < n; k++) {
      const q = sim.Q[k], e = Math.abs(q) * ts / 1000;
      let mo = 0; while (mo < 11 && t[k] >= MOIS_H[mo + 1]) mo++;
      if (q > 0) { ch += e; mch[mo] += e; } else if (q < 0) { fr += e; mfr[mo] += e; }
    }
    for (let k = 0; k + k1 <= n; k += k1) {
      let a = 0, b = 0; for (let j = k; j < k + k1; j++) { a += Math.max(sim.Q[j], 0); b += Math.max(-sim.Q[j], 0); }
      pc = Math.max(pc, a / k1 / 1000); pf = Math.max(pf, b / k1 / 1000);
    }
    let tmin = 1e9, tmax = -1e9; for (let k = 0; k < n; k++) { tmin = Math.min(tmin, sim.T[k]); tmax = Math.max(tmax, sim.T[k]); }
    return { chaud_kWh: ch, froid_kWh: fr, mensuel_chaud: mch, mensuel_froid: mfr, pointe_chaud_1h_kW: pc, pointe_froid_1h_kW: pf,
             Tmin: tmin - 273.15, Tmax: tmax - 273.15 };
  }

  // ───────────────────────── weather data (meteo.bin) ─────────────────────────
  function preparerMeteo(meta, buffer) {
    const f = new Float32Array(buffer), n = meta.n, col = {};
    meta.colonnes.forEach((c, i) => { col[c] = f.subarray(i * n, (i + 1) * n); });
    const t = new Float64Array(n); for (let k = 0; k < n; k++) t[k] = meta.t0 + k * meta.ts;
    return { n, ts: meta.ts, t, col, Id: meta.azimuts.map((a) => col["Id_" + a]) };
  }

  function chaine(M, met, P, S, H, R, W, O, pForce, scen) {
    const per = M.periodes[P], K = M.constantes, t0 = (typeof performance !== "undefined" ? performance : Date).now();
    const pr = predire(per.reseau, S, H, R, W, O), t1 = (typeof performance !== "undefined" ? performance : Date).now();
    const th = batiment(S, H, R, W, per), m = modele(th, K), u = entreesModele(th, per, O, met, K);
    const p = pForce || pr.p, sim = simuler(m, p, u, met, K, scen), t2 = (typeof performance !== "undefined" ? performance : Date).now();
    return { p, dispersion: pr.dispersion, th, m, u, sim, bilan: bilan(sim, met), ms_reseau: t1 - t0, ms_simulation: t2 - t1 };
  }

  // profil de présence : pl = {wd: [[a,b],…], we: [[a,b],…]} en heures ; jour 0 = 1er janvier, week-end = jours 2 et 3 (mod 7)
  // (reproduit exactement le profil de la base : semaine 6–8 h et 18–22 h, week-end 9–24 h)
  function presence(pl, met) {
    const n = met.n, p = new Uint8Array(n);
    for (let k = 0; k < n; k++) {
      const t = met.t[k], d = Math.floor(t / 24) % 7, h = t - 24 * Math.floor(t / 24), we = d === 2 || d === 3;
      for (const [a, b] of (we ? pl.we : pl.wd)) if (h >= a && h < b) { p[k] = 1; break; }
    }
    return p;
  }

  const api = { presence, ENTREES, IX, entrees, predire, batiment, modele, matrices, discretiser, entreesModele, simuler, bilan, preparerMeteo, chaine };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else racine.Moteur = api;
})(typeof window !== "undefined" ? window : globalThis);
