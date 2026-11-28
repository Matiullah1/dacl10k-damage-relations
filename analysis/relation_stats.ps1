# Go/no-go check for the damage-mechanism idea: measures how dacl10k classes overlap,
# sit inside and near each other in the TRAINING labels, and compares each relation with
# a "shuffled layout" null (the same classes' polygons taken from a random other image).
#
# Outputs (in -OutDir): class_stats.csv, pairs_*.csv (19x19 matrices), rules.csv, summary.txt
# Usage:  .\relation_stats.ps1                      # full training set
#         .\relation_stats.ps1 -MaxImages 200       # quick test
#         .\relation_stats.ps1 -DebugImage dacl10k_v2_train_1394   # mask overlay PNG only
param(
    [string]$DatasetDir = (Join-Path $PSScriptRoot "..\Voxel51_dacl10k"),
    [string]$OutDir = $PSScriptRoot,
    [int]$LongSide = 640,
    [int]$MaxImages = 0,
    [int]$NullDraws = 3,
    [int]$PairDraws = 1,     # shuffled-layout draws per image for the all-pairs screening (1 = original analysis)
    [int]$Seed = 42,
    [string]$DebugImage = ""
)

$code = @'
using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Web.Script.Serialization;

public static class DaclRelations
{
    public static readonly string[] Classes = {
        "Crack", "ACrack", "Wetspot", "Efflorescence", "Rust", "Rockpocket", "Hollowareas", "Cavity",
        "Spalling", "Graffiti", "Weathering", "Restformwork", "ExposedRebars",
        "Bearing", "EJoint", "Drainage", "PEquipment", "JTape", "WConccor" };
    const int NC = 19;
    const int INF = 1 << 28;

    // Neighbourhood radii as a fraction of the image's long side. 0 means "touching" (adjacent or overlapping).
    public static readonly double[] RadiusFrac = { 0.0, 0.01, 0.025, 0.05, 0.10 };
    const int NR = 5;

    class Poly { public int Cls; public List<double[]> Shapes = new List<double[]>(); }
    class Img { public string Name; public string File; public int W, H; public List<Poly> Polys = new List<Poly>(); }
    class Inst { public int Cls; public int[] Pix; }

    // Candidate mechanism rules: region of class A should lie inside / near the union of classes Bs.
    class Rule
    {
        public string Name; public int A; public int[] Bs; public bool Inside;
        public long N, Hold50, CoN, NullN;
        public long[] Near = new long[NR], CoNear = new long[NR], NullNear = new long[NR];
        public long CoHold50, NullHold50;
        public List<int> ImgsWithB = new List<int>();
    }

    static int C(string name) { int i = Array.IndexOf(Classes, name); if (i < 0) throw new Exception("unknown class " + name); return i; }

    static Rule R(string name, bool inside, string a, params string[] bs)
    {
        var r = new Rule(); r.Name = name; r.Inside = inside; r.A = C(a); r.Bs = bs.Select(C).ToArray(); return r;
    }

    static List<Rule> MakeRules()
    {
        return new List<Rule> {
            R("ExposedRebars inside Spalling|Cavity|Rockpocket", true, "ExposedRebars", "Spalling", "Cavity", "Rockpocket"),
            R("ExposedRebars inside Spalling", true, "ExposedRebars", "Spalling"),
            R("ExposedRebars near Rust", false, "ExposedRebars", "Rust"),
            R("Efflorescence near Crack|ACrack|Wetspot|EJoint|Drainage|JTape", false, "Efflorescence", "Crack", "ACrack", "Wetspot", "EJoint", "Drainage", "JTape"),
            R("Efflorescence near Crack|ACrack", false, "Efflorescence", "Crack", "ACrack"),
            R("Efflorescence near Wetspot", false, "Efflorescence", "Wetspot"),
            R("Wetspot near Crack|ACrack|EJoint|Drainage|JTape", false, "Wetspot", "Crack", "ACrack", "EJoint", "Drainage", "JTape"),
            R("Rust near ExposedRebars|Bearing|PEquipment|Drainage|EJoint", false, "Rust", "ExposedRebars", "Bearing", "PEquipment", "Drainage", "EJoint"),
            R("Spalling near ExposedRebars", false, "Spalling", "ExposedRebars"),
            R("Spalling near Rust", false, "Spalling", "Rust"),
        };
    }

    // ---------- parsing ----------
    static List<Img> Load(string samplesPath, out int trainImages, out int unknownLabels)
    {
        var ser = new JavaScriptSerializer(); ser.MaxJsonLength = int.MaxValue; ser.RecursionLimit = 1000;
        var root = (Dictionary<string, object>)ser.DeserializeObject(File.ReadAllText(samplesPath));
        var list = new List<Img>(); trainImages = 0; unknownLabels = 0;
        foreach (object so in (object[])root["samples"])
        {
            var s = (Dictionary<string, object>)so;
            var tags = s["tags"] as object[];
            if (tags == null || Array.IndexOf(tags, "train") < 0) continue;
            trainImages++;
            var md = (Dictionary<string, object>)s["metadata"];
            var img = new Img();
            img.Name = (string)s["name"]; img.File = (string)s["filepath"];
            img.W = Convert.ToInt32(md["width"]); img.H = Convert.ToInt32(md["height"]);
            object gto, plo;
            if (s.TryGetValue("semseg_ground_truth_filled", out gto) && gto != null &&
                ((Dictionary<string, object>)gto).TryGetValue("polylines", out plo) && plo != null)
            {
                foreach (object po in (object[])plo)
                {
                    var pd = (Dictionary<string, object>)po;
                    int c = Array.IndexOf(Classes, (string)pd["label"]);
                    if (c < 0) { unknownLabels++; continue; }
                    var poly = new Poly(); poly.Cls = c;
                    foreach (object shp in (object[])pd["points"])
                    {
                        var pts = (object[])shp; var arr = new double[pts.Length * 2];
                        for (int k = 0; k < pts.Length; k++)
                        {
                            var pt = (object[])pts[k];
                            arr[2 * k] = Convert.ToDouble(pt[0], CultureInfo.InvariantCulture);
                            arr[2 * k + 1] = Convert.ToDouble(pt[1], CultureInfo.InvariantCulture);
                        }
                        poly.Shapes.Add(arr);
                    }
                    img.Polys.Add(poly);
                }
            }
            list.Add(img);
        }
        return list;
    }

    // ---------- rasterisation (scanline, even-odd per shape, union of shapes) ----------
    static int[] RasterPoly(Poly p, int w, int h, byte[] tmp, out bool zeroArea)
    {
        var idx = new List<int>(); var xi = new List<double>();
        foreach (var s in p.Shapes)
        {
            int n = s.Length / 2; if (n < 3) continue;
            var xs = new double[n]; var ys = new double[n];
            double minY = double.MaxValue, maxY = double.MinValue;
            for (int k = 0; k < n; k++)
            {
                xs[k] = s[2 * k] * w; ys[k] = s[2 * k + 1] * h;
                if (ys[k] < minY) minY = ys[k]; if (ys[k] > maxY) maxY = ys[k];
            }
            int y0 = Math.Max(0, (int)Math.Floor(minY)), y1 = Math.Min(h - 1, (int)Math.Ceiling(maxY));
            for (int y = y0; y <= y1; y++)
            {
                double cy = y + 0.5; xi.Clear();
                for (int k = 0; k < n; k++)
                {
                    int k2 = (k + 1) % n; double ya = ys[k], yb = ys[k2];
                    if ((ya <= cy && yb > cy) || (yb <= cy && ya > cy))
                        xi.Add(xs[k] + (cy - ya) / (yb - ya) * (xs[k2] - xs[k]));
                }
                xi.Sort();
                for (int m = 0; m + 1 < xi.Count; m += 2)
                {
                    int xa = Math.Max(0, (int)Math.Ceiling(xi[m] - 0.5));
                    int xb = Math.Min(w - 1, (int)Math.Floor(xi[m + 1] - 0.5));
                    for (int x = xa; x <= xb; x++) { int id = y * w + x; if (tmp[id] == 0) { tmp[id] = 1; idx.Add(id); } }
                }
            }
        }
        zeroArea = idx.Count == 0;
        if (zeroArea)
        {
            // Sliver polygon thinner than a pixel at this resolution: keep its vertices so the region is not lost.
            foreach (var s in p.Shapes)
                for (int k = 0; k + 1 < s.Length; k += 2)
                {
                    int x = Math.Min(w - 1, Math.Max(0, (int)(s[k] * w))), y = Math.Min(h - 1, Math.Max(0, (int)(s[k + 1] * h)));
                    int id = y * w + x; if (tmp[id] == 0) { tmp[id] = 1; idx.Add(id); }
                }
        }
        var arr = idx.ToArray(); foreach (int id in arr) tmp[id] = 0;
        return arr;
    }

    // Two-pass 3-4 chamfer distance transform; distances are in units of 1/3 pixel.
    static int[] Chamfer(byte[] mask, int w, int h)
    {
        var d = new int[w * h];
        for (int i = 0; i < d.Length; i++) d[i] = mask[i] != 0 ? 0 : INF;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int i = y * w + x, v = d[i]; if (v == 0) continue;
                if (x > 0 && d[i - 1] + 3 < v) v = d[i - 1] + 3;
                if (y > 0)
                {
                    int u = i - w;
                    if (d[u] + 3 < v) v = d[u] + 3;
                    if (x > 0 && d[u - 1] + 4 < v) v = d[u - 1] + 4;
                    if (x < w - 1 && d[u + 1] + 4 < v) v = d[u + 1] + 4;
                }
                d[i] = v;
            }
        for (int y = h - 1; y >= 0; y--)
            for (int x = w - 1; x >= 0; x--)
            {
                int i = y * w + x, v = d[i]; if (v == 0) continue;
                if (x < w - 1 && d[i + 1] + 3 < v) v = d[i + 1] + 3;
                if (y < h - 1)
                {
                    int u = i + w;
                    if (d[u] + 3 < v) v = d[u] + 3;
                    if (x < w - 1 && d[u + 1] + 4 < v) v = d[u + 1] + 4;
                    if (x > 0 && d[u - 1] + 4 < v) v = d[u - 1] + 4;
                }
                d[i] = v;
            }
        return d;
    }

    static void Grid(Img im, int longSide, out int w, out int h)
    {
        double sc = (double)longSide / Math.Max(im.W, im.H);
        w = Math.Max(1, (int)Math.Round(im.W * sc)); h = Math.Max(1, (int)Math.Round(im.H * sc));
    }

    static int[] Thresholds(int longSide)
    {
        var t = new int[NR];
        for (int k = 0; k < NR; k++) t[k] = RadiusFrac[k] == 0 ? 4 : (int)Math.Round(3 * RadiusFrac[k] * longSide);
        return t;
    }

    // Union mask of the given classes' polygons from image src, drawn on a w x h grid.
    static byte[] UnionMask(Img src, int[] classes, int w, int h, byte[] tmp)
    {
        var m = new byte[w * h]; bool z;
        foreach (var p in src.Polys)
            if (Array.IndexOf(classes, p.Cls) >= 0)
                foreach (int id in RasterPoly(p, w, h, tmp, out z)) m[id] = 1;
        return m;
    }

    // Per-region test against a target mask + its distance map.
    static void Score(int[] pix, byte[] tMask, int[] tDist, int[] thr, out bool hold50, out bool[] near)
    {
        int inside = 0, md = INF;
        foreach (int id in pix) { if (tMask[id] != 0) inside++; if (tDist[id] < md) md = tDist[id]; }
        hold50 = inside * 2 >= pix.Length;
        near = new bool[NR];
        for (int k = 0; k < NR; k++) near[k] = md <= thr[k];
    }

    // ---------- main analysis ----------
    public static string Run(string datasetDir, string outDir, int longSide, int maxImages, int nullDraws, int pairDraws, int seed)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int trainImages, unknown;
        var imgs = Load(Path.Combine(datasetDir, "samples.json"), out trainImages, out unknown);
        var labelled = imgs.Where(i => i.Polys.Count > 0).ToList();
        if (maxImages > 0 && labelled.Count > maxImages) labelled = labelled.Take(maxImages).ToList();
        double loadSec = sw.Elapsed.TotalSeconds;

        var rules = MakeRules();
        for (int ii = 0; ii < labelled.Count; ii++)
            foreach (var r in rules)
                if (labelled[ii].Polys.Any(p => Array.IndexOf(r.Bs, p.Cls) >= 0)) r.ImgsWithB.Add(ii);

        // class-to-images index for pairwise nulls
        var imgsWithClass = new List<int>[NC];
        for (int c = 0; c < NC; c++) imgsWithClass[c] = new List<int>();
        for (int ii = 0; ii < labelled.Count; ii++)
            foreach (int c in labelled[ii].Polys.Select(p => p.Cls).Distinct()) imgsWithClass[c].Add(ii);

        var thr = Thresholds(longSide);
        var rng = new Random(seed);
        long[] classPix = new long[NC], instCount = new long[NC], zeroArea = new long[NC], polyCount = new long[NC];
        int[] imgHas = new int[NC]; long gridPixTotal = 0;
        var imgBoth = new int[NC, NC];
        var interPix = new long[NC, NC];
        var instInside50 = new long[NC, NC]; var instOverlap = new long[NC, NC];
        var instNear = new long[NC, NC, NR];
        var instCo = new long[NC, NC];                      // A regions in images where B is present
        var coNear = new long[NC, NC, NR]; var coInside50 = new long[NC, NC];
        var nullNear = new long[NC, NC, NR]; var nullInside50 = new long[NC, NC]; var nullCo = new long[NC, NC];

        for (int ii = 0; ii < labelled.Count; ii++)
        {
            var im = labelled[ii]; int w, h; Grid(im, longSide, out w, out h);
            gridPixTotal += (long)w * h;
            var tmp = new byte[w * h];
            var insts = new List<Inst>();
            var mask = new byte[NC][];
            foreach (var p in im.Polys)
            {
                bool z; var pix = RasterPoly(p, w, h, tmp, out z);
                polyCount[p.Cls]++; if (z) zeroArea[p.Cls]++;
                var inst = new Inst(); inst.Cls = p.Cls; inst.Pix = pix; insts.Add(inst);
                if (mask[p.Cls] == null) mask[p.Cls] = new byte[w * h];
                foreach (int id in pix) mask[p.Cls][id] = 1;
            }
            var present = Enumerable.Range(0, NC).Where(c => mask[c] != null).ToArray();
            var dist = new int[NC][];
            foreach (int c in present) { dist[c] = Chamfer(mask[c], w, h); imgHas[c]++; }

            // pixel-level overlap
            foreach (int a in present)
            {
                var ma = mask[a]; long cnt = 0;
                for (int id = 0; id < ma.Length; id++) if (ma[id] != 0)
                {
                    cnt++;
                    foreach (int b in present) if (b != a && mask[b][id] != 0) interPix[a, b]++;
                }
                classPix[a] += cnt;
                foreach (int b in present) if (b != a) imgBoth[a, b]++;
            }

            // pairwise null: for each present B, B's polygons from a random other image containing B
            var nullMask = new byte[NC][]; var nullDist = new int[NC][];
            foreach (int b in present)
            {
                var pool = imgsWithClass[b]; if (pool.Count < 2) continue;
                int jj; do { jj = pool[rng.Next(pool.Count)]; } while (jj == ii);
                nullMask[b] = UnionMask(labelled[jj], new[] { b }, w, h, tmp);
                nullDist[b] = Chamfer(nullMask[b], w, h);
            }

            // region-level relations
            foreach (var inst in insts)
            {
                int a = inst.Cls; instCount[a]++;
                foreach (int b in present)
                {
                    if (b == a) continue;
                    bool h50; bool[] nr;
                    Score(inst.Pix, mask[b], dist[b], thr, out h50, out nr);
                    instCo[a, b]++;
                    if (h50) { instInside50[a, b]++; coInside50[a, b]++; }
                    if (nr[0]) instOverlap[a, b]++;
                    for (int k = 0; k < NR; k++) if (nr[k]) { instNear[a, b, k]++; coNear[a, b, k]++; }
                    if (nullMask[b] != null)
                    {
                        Score(inst.Pix, nullMask[b], nullDist[b], thr, out h50, out nr);
                        nullCo[a, b]++;
                        if (h50) nullInside50[a, b]++;
                        for (int k = 0; k < NR; k++) if (nr[k]) nullNear[a, b, k]++;
                    }
                }
            }

            // further pairwise null draws (none in the original analysis, pairDraws = 1)
            for (int d = 1; d < pairDraws; d++)
            {
                foreach (int b in present)
                {
                    var pool = imgsWithClass[b]; if (pool.Count < 2) { nullMask[b] = null; continue; }
                    int jj; do { jj = pool[rng.Next(pool.Count)]; } while (jj == ii);
                    nullMask[b] = UnionMask(labelled[jj], new[] { b }, w, h, tmp);
                    nullDist[b] = Chamfer(nullMask[b], w, h);
                }
                foreach (var inst in insts)
                {
                    int a = inst.Cls;
                    foreach (int b in present)
                    {
                        if (b == a || nullMask[b] == null) continue;
                        bool h50; bool[] nr;
                        Score(inst.Pix, nullMask[b], nullDist[b], thr, out h50, out nr);
                        nullCo[a, b]++;
                        if (h50) nullInside50[a, b]++;
                        for (int k = 0; k < NR; k++) if (nr[k]) nullNear[a, b, k]++;
                    }
                }
            }

            // candidate rules (union targets), with a K-draw shuffled-layout null
            foreach (var r in rules)
            {
                var aInsts = insts.Where(t => t.Cls == r.A).ToList();
                if (aInsts.Count == 0) continue;
                bool anyB = r.Bs.Any(b => mask[b] != null);
                byte[] um = null; int[] ud = null;
                if (anyB) { um = UnionMask(im, r.Bs, w, h, tmp); ud = Chamfer(um, w, h); }
                foreach (var t in aInsts)
                {
                    r.N++;
                    if (!anyB) continue;
                    bool h50; bool[] nr; Score(t.Pix, um, ud, thr, out h50, out nr);
                    r.CoN++;
                    if (h50) { r.Hold50++; r.CoHold50++; }
                    for (int k = 0; k < NR; k++) if (nr[k]) { r.Near[k]++; r.CoNear[k]++; }
                }
                if (!anyB || r.ImgsWithB.Count < 2) continue;
                for (int d = 0; d < nullDraws; d++)
                {
                    int jj; do { jj = r.ImgsWithB[rng.Next(r.ImgsWithB.Count)]; } while (jj == ii);
                    var nm = UnionMask(labelled[jj], r.Bs, w, h, tmp); var nd = Chamfer(nm, w, h);
                    foreach (var t in aInsts)
                    {
                        bool h50; bool[] nr; Score(t.Pix, nm, nd, thr, out h50, out nr);
                        r.NullN++;
                        if (h50) r.NullHold50++;
                        for (int k = 0; k < NR; k++) if (nr[k]) r.NullNear[k]++;
                    }
                }
            }
        }

        Directory.CreateDirectory(outDir);
        var inv = CultureInfo.InvariantCulture;
        Func<long, long, string> P = (num, den) => den == 0 ? "" : ((double)num / den).ToString("0.000", inv);
        Func<double, double, string> Lift = (o, n) => n <= 0 ? "" : (o / n).ToString("0.00", inv);

        // class stats
        var cs = new StringBuilder("class,train_images_with_class,regions,regions_thinner_than_1px,mean_pixel_coverage\n");
        for (int c = 0; c < NC; c++)
            cs.AppendFormat(inv, "{0},{1},{2},{3},{4:0.0000}\n", Classes[c], imgHas[c], polyCount[c], zeroArea[c], gridPixTotal == 0 ? 0 : (double)classPix[c] / gridPixTotal);
        File.WriteAllText(Path.Combine(outDir, "class_stats.csv"), cs.ToString());

        Action<string, Func<int, int, string>> Matrix = (file, cell) =>
        {
            var sb = new StringBuilder("A \\ B," + string.Join(",", Classes) + "\n");
            for (int a = 0; a < NC; a++)
            {
                sb.Append(Classes[a]);
                for (int b = 0; b < NC; b++) sb.Append(",").Append(a == b ? "" : cell(a, b));
                sb.Append("\n");
            }
            File.WriteAllText(Path.Combine(outDir, file), sb.ToString());
        };
        Matrix("pairs_inside_pixel.csv", (a, b) => P(interPix[a, b], classPix[a]));
        Matrix("pairs_inside50_region.csv", (a, b) => P(instInside50[a, b], instCount[a]));
        for (int k = 0; k < NR; k++)
        {
            int kk = k;
            string tag = RadiusFrac[k] == 0 ? "touch" : "r" + (RadiusFrac[k] * 100).ToString("0.#", inv) + "pct";
            Matrix("pairs_near_" + tag + "_region.csv", (a, b) => P(instNear[a, b, kk], instCount[a]));
        }
        Matrix("pairs_touch_spatial_lift.csv", (a, b) => nullCo[a, b] == 0 ? "" :
            Lift((double)coNear[a, b, 0] / instCo[a, b], (double)nullNear[a, b, 0] / nullCo[a, b]));
        Matrix("pairs_cooccur_P_B_given_A.csv", (a, b) => P(imgBoth[a, b], imgHas[a]));
        Matrix("pairs_cooccur_lift.csv", (a, b) => imgHas[a] == 0 || imgHas[b] == 0 ? "" :
            Lift((double)imgBoth[a, b] / imgHas[a], (double)imgHas[b] / labelled.Count));

        // rules
        int k5 = Array.IndexOf(RadiusFrac, 0.05);
        var rs = new StringBuilder("rule,A_regions,A_regions_with_B_in_image,inside50,touch,near_1pct,near_2.5pct,near_5pct,near_10pct,cond_inside50,null_inside50,cond_near_5pct,null_near_5pct,spatial_lift_inside50,spatial_lift_near_5pct,cond_touch,null_touch,spatial_lift_touch\n");
        var sum = new StringBuilder();
        sum.AppendFormat(inv, "dacl10k relation statistics (training split)\nlabelled train images analysed: {0} of {1} train images; grid long side {2}px; null draws per image {3} (all-pairs screening {6}); seed {4}; unknown labels {5}\n",
            labelled.Count, trainImages, longSide, nullDraws, seed, unknown, pairDraws);
        sum.AppendFormat(inv, "load {0:0}s, total {1:0}s\n\n", loadSec, sw.Elapsed.TotalSeconds);
        sum.Append("Pre-registered go/no-go criterion: a rule is STRONG if it holds for >= 70% of all A regions\n(inside rules: >= 50% of the region inside B; near rules: B within 5% of the image long side)\nAND its rate is >= 1.5x the shuffled-layout null (B's layout taken from a random other image that contains B).\nGO if >= 3 rules are STRONG; PARTIAL if 1-2; NO-GO if 0.\n\n");
        int strong = 0;
        foreach (var r in rules)
        {
            double cond50 = r.CoN == 0 ? 0 : (double)r.CoHold50 / r.CoN, null50 = r.NullN == 0 ? 0 : (double)r.NullHold50 / r.NullN;
            double condN = r.CoN == 0 ? 0 : (double)r.CoNear[k5] / r.CoN, nullN = r.NullN == 0 ? 0 : (double)r.NullNear[k5] / r.NullN;
            double condT = r.CoN == 0 ? 0 : (double)r.CoNear[0] / r.CoN, nullT = r.NullN == 0 ? 0 : (double)r.NullNear[0] / r.NullN;
            rs.AppendFormat(inv, "\"{0}\",{1},{2},{3},{4},{5},{6},{7},{8},{9:0.000},{10:0.000},{11:0.000},{12:0.000},{13},{14},{15:0.000},{16:0.000},{17}\n",
                r.Name, r.N, r.CoN, P(r.Hold50, r.N), P(r.Near[0], r.N), P(r.Near[1], r.N), P(r.Near[2], r.N), P(r.Near[3], r.N), P(r.Near[4], r.N),
                cond50, null50, condN, nullN, Lift(cond50, null50), Lift(condN, nullN), condT, nullT, Lift(condT, nullT));
            double hold = r.N == 0 ? 0 : (double)(r.Inside ? r.Hold50 : r.Near[k5]) / r.N;
            double lift = r.Inside ? (null50 > 0 ? cond50 / null50 : double.PositiveInfinity) : (nullN > 0 ? condN / nullN : double.PositiveInfinity);
            bool isStrong = hold >= 0.70 && lift >= 1.5; if (isStrong) strong++;
            sum.AppendFormat(inv, "{0}{1}\n   A regions {2}; B present in image for {3:0.0}%; holds for {4:0.0}% of all A regions; spatial lift x{5:0.00}  [{6}]\n   touch {7:0.0}%  near1% {8:0.0}%  near2.5% {9:0.0}%  near5% {10:0.0}%  near10% {11:0.0}%  inside50 {12:0.0}%\n",
                r.Inside ? "[inside] " : "[near]   ", r.Name, r.N, r.N == 0 ? 0 : 100.0 * r.CoN / r.N, 100 * hold, lift, isStrong ? "STRONG" : "weak",
                100.0 * r.Near[0] / Math.Max(1, r.N), 100.0 * r.Near[1] / Math.Max(1, r.N), 100.0 * r.Near[2] / Math.Max(1, r.N), 100.0 * r.Near[3] / Math.Max(1, r.N), 100.0 * r.Near[4] / Math.Max(1, r.N), 100.0 * r.Hold50 / Math.Max(1, r.N));
        }
        File.WriteAllText(Path.Combine(outDir, "rules.csv"), rs.ToString());
        sum.AppendFormat("\nSTRONG rules: {0} of {1}  ->  {2}\n", strong, rules.Count, strong >= 3 ? "GO" : strong >= 1 ? "PARTIAL" : "NO-GO");

        // data-mined relations (pairs with >= 100 A regions co-occurring with B)
        var pairs = new List<Tuple<int, int>>();
        for (int a = 0; a < NC; a++) for (int b = 0; b < NC; b++) if (a != b && instCo[a, b] >= 100 && nullCo[a, b] > 0) pairs.Add(Tuple.Create(a, b));
        sum.Append("\nData-mined 'A mostly inside B' relations, all pairs (share of ALL A regions with >= 50% inside B; spatial lift when co-present):\n");
        foreach (var t in pairs.OrderByDescending(t => (double)instInside50[t.Item1, t.Item2] / instCount[t.Item1]))
        {
            int a = t.Item1, b = t.Item2;
            double c = (double)coInside50[a, b] / instCo[a, b], n = (double)nullInside50[a, b] / nullCo[a, b];
            sum.AppendFormat(inv, "   {0,-14} inside {1,-14} {2,5:0.0}% of A regions  (co-present {3,5:0.0}% vs null {4,5:0.0}%, lift {5})\n",
                Classes[a], Classes[b], 100.0 * instInside50[a, b] / instCount[a], 100 * c, 100 * n, Lift(c, n));
        }
        sum.Append("\nData-mined 'A touches B' relations, all pairs, ranked by spatial lift (co-present rate vs shuffled null; >= 100 co-present A regions):\n");
        foreach (var t in pairs.OrderByDescending(t => ((double)coNear[t.Item1, t.Item2, 0] / instCo[t.Item1, t.Item2]) / Math.Max(1e-9, (double)nullNear[t.Item1, t.Item2, 0] / nullCo[t.Item1, t.Item2])))
        {
            int a = t.Item1, b = t.Item2;
            double c = (double)coNear[a, b, 0] / instCo[a, b], n = (double)nullNear[a, b, 0] / nullCo[a, b];
            sum.AppendFormat(inv, "   {0,-14} touches {1,-14} co-present {2,5:0.0}% vs null {3,5:0.0}%  lift {4}   (of all A regions: {5:0.0}%)\n",
                Classes[a], Classes[b], 100 * c, 100 * n, Lift(c, n), 100.0 * instNear[a, b, 0] / instCount[a]);
        }
        File.WriteAllText(Path.Combine(outDir, "summary.txt"), sum.ToString());
        return sum.ToString();
    }

    // ---------- sanity check: overlay the rasterised masks + GDI+ polygon outlines on the image ----------
    public static string DumpOverlay(string datasetDir, string name, string outPng, int longSide)
    {
        int ti, unk; var img = Load(Path.Combine(datasetDir, "samples.json"), out ti, out unk).FirstOrDefault(i => i.Name == name);
        if (img == null) return "image not found: " + name;
        int w, h; Grid(img, longSide, out w, out h);
        var colors = new[] { Color.Red, Color.Orange, Color.Cyan, Color.White, Color.SaddleBrown, Color.Magenta, Color.Yellow, Color.Lime,
            Color.Blue, Color.Pink, Color.Olive, Color.Purple, Color.DarkRed, Color.Teal, Color.Gold, Color.Navy, Color.Gray, Color.Coral, Color.Black };
        using (var src = new Bitmap(Path.Combine(datasetDir, img.File.Replace('/', Path.DirectorySeparatorChar))))
        using (var bmp = new Bitmap(src, w, h))
        {
            var tmp = new byte[w * h]; var legend = new StringBuilder();
            foreach (var p in img.Polys)
            {
                bool z; var pix = RasterPoly(p, w, h, tmp, out z); var col = colors[p.Cls];
                foreach (int id in pix)
                {
                    int x = id % w, y = id / w; var o = bmp.GetPixel(x, y);
                    bmp.SetPixel(x, y, Color.FromArgb((o.R + col.R) / 2, (o.G + col.G) / 2, (o.B + col.B) / 2));
                }
                legend.AppendFormat("{0} ({1}) {2}px; ", Classes[p.Cls], col.Name, pix.Length);
            }
            using (var g = Graphics.FromImage(bmp))
                foreach (var p in img.Polys)
                    foreach (var s in p.Shapes)
                    {
                        var pts = new PointF[s.Length / 2];
                        for (int k = 0; k < pts.Length; k++) pts[k] = new PointF((float)(s[2 * k] * w), (float)(s[2 * k + 1] * h));
                        if (pts.Length >= 2) g.DrawPolygon(new Pen(colors[p.Cls], 1), pts);
                    }
            bmp.Save(outPng, System.Drawing.Imaging.ImageFormat.Png);
            return string.Format("{0}: {1}x{2} -> {3}x{4} grid; {5}", name, img.W, img.H, w, h, legend);
        }
    }
}
'@

Add-Type -TypeDefinition $code -Language CSharp -ReferencedAssemblies System.Web.Extensions, System.Drawing
$DatasetDir = (Resolve-Path $DatasetDir).Path
New-Item -ItemType Directory -Force $OutDir | Out-Null

if ($DebugImage) {
    [DaclRelations]::DumpOverlay($DatasetDir, $DebugImage, (Join-Path $OutDir "debug_$DebugImage.png"), $LongSide)
} else {
    [DaclRelations]::Run($DatasetDir, $OutDir, $LongSide, $MaxImages, $NullDraws, $PairDraws, $Seed)
}
