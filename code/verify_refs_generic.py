"""verify_refs_generic.py -- every reference of bib_items.json: the DOI resolves
on Crossref and the bibitem title matches the Crossref title; also compares
first-author surname, year and volume.  Generic User-Agent (no personal data).
Output: notes/ref_verification.txt"""
import json, os, re, time, urllib.request, urllib.parse, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__))
items = json.load(open(os.path.join(HERE, "bib_items.json")))
UA = "ref-verify/1.0 (generic research client)"

def norm(t):
    t = t.replace('\\"u', "u").replace("\\`e", "e").replace("\\c{c}", "c")
    t = unicodedata.normalize("NFKD", t)
    t = re.sub(r"\\[a-zA-Z]+", "", t)
    return re.sub(r"[^a-z0-9]", "", t.lower())

def cr(doi):
    for a in range(4):
        try:
            r = urllib.request.Request("https://api.crossref.org/works/" + urllib.parse.quote(doi),
                                       headers={"User-Agent": UA})
            return json.load(urllib.request.urlopen(r, timeout=30))["message"]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (a + 1))
        except Exception:
            time.sleep(2 * (a + 1))
    return "NET"

out, bad = [], 0
for k, v in items.items():
    s = " ".join(v.split())
    doi = re.search(r"doi:~?(\S+?)\.?$", s).group(1)
    title = re.search(r"``(.+?),?''", s).group(1)
    m = cr(doi)
    if m is None or m == "NET":
        out.append(f"XX {k}: DOI {doi} -> {m}"); bad += 1; continue
    ct = re.sub(r"<[^>]+>", "", (m.get("title") or [""])[0])
    ok_t = norm(ct).startswith(norm(title)[:60]) or norm(title).startswith(norm(ct)[:60])
    fam = norm((m.get("author") or [{}])[0].get("family", ""))
    ok_a = fam[:5] in norm(s.split("``")[0]) if fam else True
    yr = str((m.get("issued", {}).get("date-parts") or [[0]])[0][0])
    ok_y = yr in s
    vol = m.get("volume", "")
    ok_v = (not vol) or f"vol.~{vol}" in s or f"vol. {vol}" in s
    flag = "OK" if (ok_t and ok_a and ok_y and ok_v) else "!!"
    if flag != "OK":
        bad += 1
    out.append(f"{flag} {k}: {doi} | title {'ok' if ok_t else 'MISMATCH: '+ct} | "
               f"author {'ok' if ok_a else 'MISMATCH '+fam} | year {yr if ok_y else 'MISMATCH '+yr} | "
               f"vol {'ok' if ok_v else 'MISMATCH '+vol}")
    time.sleep(0.3)
out.append(f"TOTAL {len(items)}  problems {bad}")
txt = "\n".join(out)
open(os.path.join(HERE, "..", "notes", "ref_verification.txt"), "w").write(txt + "\n")
print(txt)
