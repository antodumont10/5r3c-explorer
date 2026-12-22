// moteur_v1.js – modèle 5R3C v1.0 (01_modele, étiquette git v1.0), porté de Python pour la page web.
// v1.0 : un seul réseau de neurones (S, H, R, W, O, pente du toit, période, typologie 4/3/2 façades),
// toits en pente avec fenêtres de toit, murs mitoyens (demi-mur dans le nœud de masse), sol EN ISO 13370 + T_gr(t).
// Fonctionne dans le navigateur (window.MoteurV1) et dans node (module.exports).
(function (racine) {
  "use strict";
  const ENTREES = ["T_ext", "T_sol", "Q_op", "Q_sol", "Q_hc", "Q_conv", "Q_rad"];
  const IX = Object.fromEntries(ENTREES.map((n, i) => [n, i]));
  const ALPHA_FEN = 0.452, TAU_REF = 0.363, PERS = ["P1", "P2", "P3", "P4", "P5", "P6"];
  const MITO = { "4f": 0, "3f": 1, "2f": 2 };
  const rad = Math.PI / 180;

  // ───────────────────────── réseaux (scikit-learn MLP, normalisations) ─────────────────────────
  function mlp(nn, x) {
    const z = x.map((v, i) => (v - nn.x_mean[i]) / nn.x_scale[i]);
    const act = nn.activation === "tanh" ? Math.tanh : (h) => Math.max(h, 0);
    const Y = nn.reseaux.map((couches) => {
      let h = z;
      couches.forEach(([Wk, bk], k) => {
        const o = bk.slice();
        for (let i = 0; i < h.length; i++) { const hi = h[i], row = Wk[i]; for (let j = 0; j < o.length; j++) o[j] += hi * row[j]; }
        h = k < couches.length - 1 ? o.map(act) : o;
      });
      return h.map((v, j) => v * nn.y_scale[j] + nn.y_mean[j]);
    });
    const n = Y.length, m = Y[0].map((_, j) => Y.reduce((s, y) => s + y[j], 0) / n);
    const sd = m.map((mj, j) => Math.sqrt(Y.reduce((s, y) => s + (y[j] - mj) ** 2, 0) / n));
    return { m, sd };
  }
  // entrées du réseau : mêmes règles que rc5r3c/reseau_v1.entrees
  function entreesReseau(S, H, R, W, O, pente, typo, P) {
    const nm = MITO[typo], L = Math.sqrt(S * R), l = Math.sqrt(S / R), t = pente * rad;
    const pignon = pente > 0 ? l * l * Math.tan(t) / 4 : 0, V = S * H + L * l * l * Math.tan(t) / 4;
    const A_toit = pente > 0 ? S / Math.cos(t) : S, A_fac = 2 * L * H + (2 - nm) * l * H, A_vit = W * A_fac;
    const A_mur_op = A_fac - A_vit + (2 - nm) * pignon, A_vit_toit = pente > 0 ? S / 12 : 0, P_exp = 2 * L + (2 - nm) * l;
    const A_dep = A_mur_op + A_vit + A_toit + S;
    return [S, H, R, W, Math.sin(O * rad), Math.cos(O * rad), pente, pente === 0 ? 1 : 0, nm, Math.log(S), L, l, V, A_toit,
            A_mur_op, A_vit, A_vit_toit, nm * (l * H + pignon), P_exp, Math.round(H / 3), A_dep / V, (A_vit + A_vit_toit) / S]
      .concat(PERS.map((p) => (p === P ? 1 : 0)));
  }
  function predire(M, S, H, R, W, O, pente, typo, P) {
    const x = entreesReseau(S, H, R, W, O, pente, typo, P), r = mlp(M.reseau, x), s = mlp(M.norton, x).m;
    return { p: r.m.map((v) => 10 ** v), dispersion: r.sd.map((v) => 100 * (10 ** v - 1)),
             s_m: Math.min(Math.max(s[0], 0), 1), s_f: Math.min(Math.max(s[1], 0), 1) };
  }

  // ───────────────────────── sol EN ISO 13370 (rc5r3c/v1.sol_iso13370) ─────────────────────────
  function solISO(A, P, per, K) {
    const I = K.ISO, Rf = per.Rf_dalle, w = per.e_mur, lam = I.LAM;
    const B = A / (0.5 * P), dt = w + lam * (I.RSI + Rf + I.RSE);
    const U = dt < B ? 2 * lam / (Math.PI * B + dt) * Math.log(Math.PI * B / dt + 1) : lam / (0.457 * B + dt);
    const delta = Math.sqrt(3.15e7 * lam / (Math.PI * I.RHOC));
    const Hpe = 0.37 * P * lam * Math.log(delta / dt + 1), beta = 1.5 - 0.42 * Math.log(delta / (dt + 1));
    return { U_ISO: U, Hpe_sur_Hg: Hpe / (U * A), beta_mois: beta, B, P };
  }
  // sinusoïde annuelle de T_ext (moyennes journalières) : T_moy, T_ampl, j_min (comme 10_climats_v1.climat_epw)
  function climatSol(met) {
    const n = met.n, ts = met.ts, nj = 365, day = new Float64Array(nj), cnt = new Float64Array(nj);
    for (let k = 0; k < n; k++) { const d = Math.floor(met.t[k] / 24); if (d >= 0 && d < nj) { day[d] += met.col.T_ext[k]; cnt[d]++; } }
    let a = 0, b = 0, c = 0, N = 0; const w = 2 * Math.PI / 365;
    for (let d = 0; d < nj; d++) if (cnt[d]) { const T = day[d] / cnt[d], x = d + 0.5; a += T; b += T * Math.cos(w * x); c += T * Math.sin(w * x); N++; }
    a /= N; b *= 2 / N; c *= 2 / N;
    const amp = Math.hypot(b, c), jmax = ((Math.atan2(c, b) / w) % 365 + 365) % 365;
    void ts; return { T_moy: a, T_ampl: amp, j_min: (jmax + 365 / 2) % 365 };
  }
  const tGr = (t_h, s) => s.T_moy - s.Hpe_sur_Hg * s.T_ampl * Math.cos(2 * Math.PI * (t_h / 24 - (s.j_min + s.beta_mois * 365 / 12)) / 365);

  // ───────────────────────── description du bâtiment (comme theorie.parametres_theoriques, v1.0) ─────────────────────────
  // façades : front = N (azimut 180), back = S (0), side1 = E (270), side2 = W (90), dans le repère du bâtiment.
  // 3 façades : side2 (W) mitoyen ; 2 façades : side1 et side2 mitoyens. Toit en pente : pans N et S, pignons E et W.
  function batiment(S, H, R, W, pente, typo, per, K) {
    const L = Math.sqrt(S * R), l = Math.sqrt(S / R), FF = per.FFRAME, t = pente * rad, nm = MITO[typo];
    const pignon = pente > 0 ? l * l * Math.tan(t) / 4 : 0;
    const mito = { side1: nm === 2, side2: nm >= 1 };
    const FAC = [["front", 180, L, 0], ["back", 0, L, 0], ["side1", 270, l, pignon], ["side2", 90, l, pignon]];
    const op = {}, vit = {}, az = {};
    let S_mur = 0, S_cadre = 0, A_fen = 0, A_mito = 0, Fs = 0;
    for (const [f, a, cote, pg] of FAC) {
      az[f] = a;
      const Aw = cote * H * W, mur = cote * H - Aw + pg;
      if (mito[f]) { op[f] = 0; vit[f] = 0; A_mito += cote * H + pg; continue; }
      op[f] = mur + Aw * FF; vit[f] = Aw * (1 - FF);
      S_mur += mur; S_cadre += Aw * FF; A_fen += Aw; Fs += 0.5 * Aw;
    }
    const vit_toit = {}; let A_toit = S, A_cadre_toit = 0;
    if (pente > 0) {
      const Apan = S / (2 * Math.cos(t)), Af = K.FRACTION_FEN_TOIT * S / 2, fs = (1 + Math.cos(t)) / 2;
      A_toit = 2 * (Apan - Af); A_cadre_toit = 2 * Af * FF; vit_toit.N = Af * (1 - FF); vit_toit.S = Af * (1 - FF);
      A_fen += 2 * Af; Fs += 2 * Af * fs;
    }
    const nNiv = Math.max(0, Math.floor(H / 3 + 1e-9) - 1);
    const volume = S * H + L * l * l * Math.tan(t) / 4;
    const A_env_opaque = S_mur + A_toit, A_env = A_env_opaque + S_cadre + A_cadre_toit;
    return {
      S, H, R, W, L, l, pente, typo, op, vit, az, vit_toit, A_toit, A_cadre_toit, A_pl: S, A_fen, A_vitrage: A_fen * (1 - FF),
      A_env_opaque, A_env, A_int_faces: 2 * S * nNiv + 2 * (L + l) * H + A_mito, A_mitoyen: A_mito,
      volume, C_air: 1.2 * volume / 3.6, R_fen: A_fen > 0 ? 1 / (per.U_w * A_fen) : 1e9, Rse_env: K.RSE_EXT / A_env_opaque,
      F_ciel_fen: A_fen > 0 ? Fs / A_fen : 0.5, F_ciel_toit: (1 + Math.cos(t)) / 2,
      g_sur_Tsol: per.g_sur_Tsol, tau_hem: per.tau_hem, surface_plancher: S * Math.round(H / 3),
      P_expose: { "4f": 2 * (L + l), "3f": 2 * L + l, "2f": 2 * L }[typo]
    };
  }

  // ───────────────────────── modèle (comme rc5r3c/modele.py) ─────────────────────────
  function modele(th, K, s_m, s_f) {
    const m = { th, R_fen: th.R_fen, V: th.volume, Rse: th.Rse_env, s_m, s_f };
    const A_env = th.A_env, A_pl = th.A_pl, A_int = th.A_int_faces, ab = K.ABS;
    const tot = A_env + A_pl + A_int;
    m.r_m = (A_env + A_int) / tot; m.r_pl = A_pl / tot;
    const we = A_env * ab, wp = A_pl * ab, wi = A_int * ab;
    m.f_m = (we + wi) / (we + wp + wi); m.f_pl = wp / (we + wp + wi);
    m.a_verre = Math.max(th.g_sur_Tsol - 1, 0);
    if (th.A_fen > 0) {
      const aop = th.A_env_opaque * ab + A_pl * ab + A_int * ab, af = 0.4531 + 0.1645 * th.tau_hem;
      m.phi = aop / (aop + af * th.A_fen);
      m.f_m *= m.phi; m.f_pl *= m.phi; m.a_verre += (1 - m.phi) * (ALPHA_FEN - TAU_REF) / af;
    } else m.phi = 1;
    m.a_verre += (1 - s_m) * m.f_m + (1 - s_f) * m.f_pl;
    m.f_m *= s_m; m.f_pl *= s_f;
    m.r_air = (1 - s_m) * m.r_m + (1 - s_f) * m.r_pl; m.r_m *= s_m; m.r_pl *= s_f;
    if (th.A_fen > 0) {
      const Aw = th.A_fen, gf = 1 / th.R_fen, hc = K.H_C_FEN, hr = K.H_R_FEN;
      const Rg = Math.max(1 / gf - 1 / (Aw * (hc + hr)), 1e-6);
      const Am = th.A_env_opaque + A_int, wm = Am / (Am + A_pl), wpp = A_pl / (Am + A_pl);
      const G = { air: Aw * (hc + hr * ((1 - s_m) * wm + (1 - s_f) * wpp)), m: Aw * hr * s_m * wm, p: Aw * hr * s_f * wpp, ext: 1 / Rg };
      const St = G.air + G.m + G.p + G.ext, g = (i, j) => G[i] * G[j] / St;
      m.fen = { ae: g("air", "ext"), me: g("m", "ext"), pe: g("p", "ext"), am: g("air", "m"), ap: g("air", "p"), mp: g("m", "p") };
    } else m.fen = null;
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
  function mul(a, b) {
    const n = a.length, k = b.length, mc = b[0].length, c = Array.from({ length: n }, () => new Array(mc).fill(0));
    for (let i = 0; i < n; i++) for (let q = 0; q < k; q++) { const v = a[i][q]; if (v) for (let j = 0; j < mc; j++) c[i][j] += v * b[q][j]; }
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

  // ───────────────────────── sollicitations (comme rc5r3c/entrees.py, solaire « meteo2 ») ─────────────────────────
  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    let i = 1; while (xs[i] < x) i++;
    const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] + t * (ys[i] - ys[i - 1]);
  }
  function entreesModele(th, per, O, met, K, sol) {
    const n = met.n, c = met.col, sig = K.SIGMA, Id = met.Id;
    const u = Array.from({ length: 7 }, () => new Float64Array(n));
    const tsol = per.tsol, tdif = tsol.ts_h * K.TAU_DIFFUS / TAU_REF;
    const fac = Object.keys(th.op).filter((f) => th.op[f] > 0 || th.vit[f] > 0), Qs = new Float64Array(n);
    const Aw = th.A_fen, sumOp = fac.reduce((s, f) => s + th.op[f], 0);
    const ang = (a) => ((a % 360) + 360) % 360;
    const idx = (a) => { const i = Math.floor(a / 45) % 8, t = (a - 45 * Math.floor(a / 45)) / 45; return [i, (i + 1) % 8, t]; };
    const az = fac.map((f) => ang(th.az[f] + O)), azi = az.map(idx);
    const beta = th.pente * rad, pans = th.pente > 0 ? [["N", ang(180 + O)], ["S", ang(O)]] : [];
    const pazi = pans.map(([, a]) => idx(a)), cb = Math.cos(beta), sb = Math.sin(beta);
    for (let k = 0; k < n; k++) {
      const Te = c.T_ext[k] + 273.15, Tc = c.T_sky[k] + 273.15, hr = 4 * sig * ((Te + Tc) / 2) ** 3, ciel = K.EPS * hr * (Tc - Te);
      const Z = c.AZEN[k] * rad, A = c.AAZM[k] * rad, dni = c.DNI[k], up = Math.cos(Z) > 0;
      const DHI = Math.max(c.I_h[k] - (up ? dni * Math.cos(Z) : 0), 0);
      let Qm = 0, Qsol = 0;
      for (let j = 0; j < fac.length; j++) {
        const g = az[j] * rad, cc = up ? Math.max(Math.sin(Z) * Math.cos(A - g), 0) : 0, Ib = dni * cc;
        const [i0, i1, t] = azi[j], idf = Id[i0][k] * (1 - t) + Id[i1][k] * t;
        Qm += (Ib + idf) * th.op[fac[j]];
        const vg = th.vit[fac[j]];
        if (vg > 0) { const theta = Math.acos(Math.min(Math.max(cc, 0), 1)) / rad; Qsol += vg * (interp(theta, tsol.ang, tsol.ts) * Ib + tdif * idf); }
      }
      let Itoit = c.I_h[k];
      if (pans.length) {
        Itoit = 0;
        for (let j = 0; j < 2; j++) {
          const g = pans[j][1] * rad, cc = up ? Math.max(cb * Math.cos(Z) + sb * Math.sin(Z) * Math.cos(A - g), 0) : 0, Ib = dni * cc;
          const [i0, i1, t] = pazi[j], idv = Id[i0][k] * (1 - t) + Id[i1][k] * t, idf = DHI + (idv - DHI) * (1 - cb);
          Itoit += 0.5 * (Ib + idf);
          const vg = th.vit_toit[pans[j][0]];
          if (vg > 0) { const theta = Math.acos(Math.min(Math.max(cc, 0), 1)) / rad; Qsol += vg * (interp(theta, tsol.ang, tsol.ts) * Ib + tdif * idf); }
        }
      }
      const Ar = th.A_toit + th.A_cadre_toit;
      u[IX.T_ext][k] = Te; u[IX.T_sol][k] = tGr(met.t[k], sol) + 273.15;
      u[IX.Q_op][k] = Itoit * Ar * K.ABS + ciel * th.F_ciel_toit * Ar + Qm * K.ABS + ciel * K.F_CIEL_MUR * sumOp;
      Qs[k] = Qsol;
      if (Aw > 0) { const Rse_w = 1 / (Aw * (K.H_EXT_FEN + hr)); u[IX.Q_conv][k] = ciel * th.F_ciel_fen * Aw * Rse_w / th.R_fen; }
    }
    for (let k = 0; k < n; k++) u[IX.Q_sol][k] = Qs[Math.min(k + 1, n - 1)];      // TRNSYS imprime la moyenne du pas passé
    return u;
  }

  // ───────────────────────── simulation en mode consigne (Modele5R3C.simuler_consigne) ─────────────────────────
  // scen : {occ, red, froid (°C ; null = pas de refroidissement), presence (Uint8Array), ach_pres, ach_abs, inf, eta, t_bypass, nuit}
  function simuler(m, p, u, met, K, scen) {
    const n = met.n, ts = met.ts, ih = IX.Q_hc, c = met.col;
    const sc = scen || { occ: 20, red: 16, froid: null };
    const cons = (v) => (v < -50 ? v : v > 18 ? sc.occ : sc.red);
    const pres = sc.presence || null, achP = sc.ach_pres ?? 0.87, achA = sc.ach_abs ?? 0.37;
    // ventilation : débit du scénario (ou de la météo), récupération de chaleur eta (double flux) contournée si T_ext >= t_bypass,
    // plus l'infiltration inf (jamais récupérée). Sans inf ni eta : comportement d'avant (ach_pres/ach_abs incluent l'infiltration).
    const inf = sc.inf ?? 0, eta = sc.eta ?? 0, tby = sc.t_bypass ?? 18;
    const ventk = (k) => (pres ? (pres[k] ? achP : achA) : c.ach[k]);
    const achk = (k) => inf + ventk(k) * (eta > 0 && c.T_ext[k] < tby ? 1 - eta : 1);
    const tsetk = (k) => (pres ? (pres[k] ? sc.occ : sc.red) : cons(c.Tset[k]));
    const froid = sc.froid == null ? 99 : sc.froid;
    // ventilation de nuit en été (fenêtres ouvertes) : sc.nuit = {ach, h0, h1, tin, dT, mois:[m0, m1]}
    // ajoutée quand l'heure est dans [h0, 24[ ∪ [0, h1[, le mois dans [m0, m1], T_int > tin et T_ext < T_int − dT.
    const nt = sc.nuit || null, MH = [0, 744, 1416, 2160, 2880, 3624, 4344, 5088, 5832, 6552, 7296, 8016, 8760];
    const ouvert = (k, Ti) => {
      if (!nt) return false;
      const t = met.t[k], h = t % 24, d = t % 8760; let mo = 0; while (mo < 11 && d >= MH[mo + 1]) mo++;
      return mo >= nt.mois[0] && mo <= nt.mois[1] && (h >= nt.h0 || h < nt.h1) && Ti - 273.15 > nt.tin && c.T_ext[k] < Ti - 273.15 - nt.dT;
    };
    const niv = [], mats = [];
    const matk = (a) => {
      const H = Math.round(K.RHO_C_AIR * m.V * a * 1e6) / 1e6;
      let i = niv.indexOf(H); if (i < 0) { niv.push(H); i = niv.length - 1; mats.push(discretiser(m, p, ts, H)); }
      return mats[i];
    };
    let z = [288.15, 288.15, 288.15];
    const T = new Float64Array(n), Q = new Float64Array(n), Tm = new Float64Array(n), Tf = new Float64Array(n), uk = new Array(7).fill(0);
    const ACH = new Float32Array(n), SH = new Float32Array(n), SC = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      T[k] = z[0]; Tm[k] = z[1]; Tf[k] = z[2];
      const ak = achk(k) + (ouvert(k, z[0]) ? nt.ach : 0), { Ad, Bd } = matk(ak);
      for (let j = 0; j < 7; j++) uk[j] = j === ih ? 0 : u[j][k];
      const zf = [0, 1, 2].map((i) => Ad[i][0] * z[0] + Ad[i][1] * z[1] + Ad[i][2] * z[2] + Bd[i].reduce((s, b, j) => s + b * uk[j], 0));
      const kk = Math.min(k + 1, n - 1), Ts = tsetk(kk);
      ACH[k] = ak; SH[k] = Ts; SC[k] = froid;
      if (Ts > -50 && zf[0] < Ts + 273.15) {
        const q = (Ts + 273.15 - zf[0]) / Bd[0][ih]; for (let i = 0; i < 3; i++) zf[i] += Bd[i][ih] * q; Q[k] = q;
      } else if (froid < 90 && zf[0] > froid + 273.15) {
        const q = (froid + 273.15 - zf[0]) / Bd[0][ih]; for (let i = 0; i < 3; i++) zf[i] += Bd[i][ih] * q; Q[k] = q;
      }
      z = zf;
    }
    return { T, Q, Tm, Tf, ACH, SH, SC };
  }

  // ───────────────────────── indicateurs ─────────────────────────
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
  function preparerMeteo(meta, buffer, climat) {
    const f = new Float32Array(buffer), n = meta.n, col = {};
    meta.colonnes.forEach((c, i) => { col[c] = f.subarray(i * n, (i + 1) * n); });
    const t = new Float64Array(n); for (let k = 0; k < n; k++) t[k] = meta.t0 + k * meta.ts;
    const met = { n, ts: meta.ts, t, col, Id: meta.azimuts.map((a) => col["Id_" + a]) };
    met.climat = climat || climatSol(met);
    return met;
  }
  function presence(pl, met) {
    const n = met.n, p = new Uint8Array(n);
    for (let k = 0; k < n; k++) {
      const t = met.t[k], d = Math.floor(t / 24) % 7, h = t - 24 * Math.floor(t / 24), we = d === 2 || d === 3;
      for (const [a, b] of (we ? pl.we : pl.wd)) if (h >= a && h < b) { p[k] = 1; break; }
    }
    return p;
  }
  const now = () => (typeof performance !== "undefined" ? performance : Date).now();
  // d = {P, S, H, R, W, O, pente, typo}
  function chaine(M, met, d, pForce, scen) {
    const per = M.periodes[d.P], K = M.constantes, t0 = now();
    const pr = predire(M, d.S, d.H, d.R, d.W, d.O, d.pente, d.typo, d.P), t1 = now();
    const th = batiment(d.S, d.H, d.R, d.W, d.pente, d.typo, per, K), m = modele(th, K, pr.s_m, pr.s_f);
    const sol = { ...solISO(d.S, th.P_expose, per, K), ...met.climat };
    const u = entreesModele(th, per, d.O, met, K, sol);
    const p = pForce || pr.p, sim = simuler(m, p, u, met, K, scen), t2 = now();
    return { p, dispersion: pr.dispersion, th, m, u, sol, sim, bilan: bilan(sim, met), ms_reseau: t1 - t0, ms_simulation: t2 - t1 };
  }

  const api = { PERS, ENTREES, IX, MITO, entreesReseau, predire, solISO, climatSol, tGr, batiment, modele, matrices, discretiser,
                entreesModele, simuler, bilan, preparerMeteo, presence, chaine };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else racine.MoteurV1 = api;
})(typeof window !== "undefined" ? window : globalThis);
