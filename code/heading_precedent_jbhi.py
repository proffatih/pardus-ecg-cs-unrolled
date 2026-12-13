import json, urllib.request, urllib.parse, re, xml.etree.ElementTree as ET, sys
q='JOURNAL:"IEEE J Biomed Health Inform" AND IN_EPMC:y AND OPEN_ACCESS:y AND PUB_YEAR:[2023 TO 2026]'
u="https://www.ebi.ac.uk/europepmc/webservices/rest/search?"+urllib.parse.urlencode({"query":q,"format":"json","pageSize":60,"resultType":"lite"})
r=json.load(urllib.request.urlopen(u,timeout=60))
print("hits",r["hitCount"])
rows=[]
for it in r["resultList"]["result"]:
    pmc=it.get("pmcid")
    if not pmc: continue
    try:
        x=urllib.request.urlopen(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML",timeout=60).read()
        root=ET.fromstring(x)
    except Exception as e:
        continue
    body=root.find(".//body")
    if body is None: continue
    def walk(sec,depth,acc):
        for s in sec.findall("sec"):
            t=s.find("title"); title=(t.text or "") if t is not None else ""
            words=sum(len(("".join(p.itertext())).split()) for p in s.findall("p"))
            acc.append((depth,title,words)); walk(s,depth+1,acc)
    acc=[]; walk(body,1,acc)
    if not acc: continue
    tw=len(" ".join("".join(p.itertext()) for p in body.iter("p")).split())
    n1=sum(1 for a in acc if a[0]==1); n2=sum(1 for a in acc if a[0]==2); n3=sum(1 for a in acc if a[0]>=3)
    rows.append((pmc,it.get("pubYear"),tw,n1,n2,n3,round(tw/len(acc)),it.get("title","")[:70]))
for r_ in rows: print(*r_, sep="\t")
import statistics as st
print("N",len(rows),"median words/heading",st.median(r_[6] for r_ in rows),"median n2",st.median(r_[4] for r_ in rows),"share with n3>0",sum(r_[5]>0 for r_ in rows)/len(rows), "median total words", st.median(r_[2] for r_ in rows), "median headings", st.median(r_[3]+r_[4]+r_[5] for r_ in rows))
