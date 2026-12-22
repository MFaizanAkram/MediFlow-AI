"""MediFlow AI: reproduce cleaning of uploaded Zenodo simulation CSVs.
Usage: python prepare_data.py '/path/to/datset for adl.zip' output_directory
Never fabricates observation records or inferred departments.
"""
import csv, io, zipfile, pathlib, json, collections, datetime, sys
from statistics import mean
if len(sys.argv) < 2:
    raise SystemExit("Usage: python prepare_data.py INPUT.zip [OUTPUT_DIRECTORY]")
SOURCE = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parent
OUT.mkdir(parents=True,exist_ok=True)
DATE='%m/%d/%Y %H:%M:%S'  # provisional: verify from date distributions
COLS=['source_file','service','patient_id','patient_type','arrival_time','exit_time','reported_wait_min','elapsed_min','queue_before','queue_after','queue_difference','resource','utilization_reported','length_of_stay_min','los_without_queues_min','satisfaction_reported','new_patient']
entries=[];counts={}; invalid=[]
def num(s):
 s=(s or '').strip().strip('"')
 if not s: return ''
 try:return float(s.replace(',','.'))
 except:return ''
def stamp(s):
 s=(s or '').strip()
 if not s:return ''
 try:return datetime.datetime.strptime(s,DATE).isoformat(sep=' ')
 except:invalid.append(['timestamp',s]);return ''
with zipfile.ZipFile(SOURCE) as z:
 for path in z.namelist():
  if not path.lower().endswith('.csv'):continue
  name=path.rsplit('/',1)[-1];service=name[:-4]
  raw=z.read(path).decode('utf-8-sig',errors='replace'); lines=list(csv.DictReader(io.StringIO(raw),delimiter=';'))
  counts[name]=len(lines)
  for rec in lines:
   r={k.strip(): (v or '').strip().strip('"') for k,v in rec.items() if k is not None}
   arrival_key=next((k for k in r if 'Arrival Time' in k),None)
   exit_key=next((k for k in r if 'Exiting Time' in k),None)
   wait_key=next((k for k in r if 'Waiting Time' in k),None)
   at=stamp(r.get(arrival_key,'')) if arrival_key else ''
   et=stamp(r.get(exit_key,'')) if exit_key else ''
   elapsed=round((datetime.datetime.fromisoformat(et)-datetime.datetime.fromisoformat(at)).total_seconds()/60,5) if at and et else ''
   out={'source_file':name,'service':service,'patient_id':r.get('Patient ID',''),'patient_type':r.get('Patient Type',''),
    'arrival_time':at,'exit_time':et,'reported_wait_min':num(r.get(wait_key,'')) if wait_key else '',
    'elapsed_min':elapsed,'queue_before':num(r.get('Queue Count Before Processing','')),
    'queue_after':num(r.get('Queue Count After Processing','')),'queue_difference':num(r.get('Queue Difference','')),
    'resource':r.get('Resource Used',r.get('Resourse Used','')),
    'utilization_reported':num(r.get('Utilization %','')),
    'length_of_stay_min':num(r.get('Length of Stay (min)','') or r.get('Length of Stay (min) ','')),
    'los_without_queues_min':num(r.get('LOS without Queues (min)','')),
    'satisfaction_reported':num(r.get('Satisfaction %','')),
    'new_patient':r.get('New Patient?','')}
   entries.append(out)
def write(name,cols,rows):
 with (OUT/name).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
write('service_events_clean.csv',COLS,entries)
by_pat=collections.defaultdict(list)
for e in entries:by_pat[e['patient_id']].append(e)
journeys=[];links=[]
for pid,ev in sorted(by_pat.items(), key=lambda x:int(x[0]) if x[0].isdigit() else x[0]):
 ordered=sorted([v for v in ev if v['arrival_time']],key=lambda a:(a['arrival_time'],a['exit_time']))
 for idx,v in enumerate(ordered):
  journeys.append({'patient_id':pid,'step':idx+1,'service':v['service'],'arrival_time':v['arrival_time'],'exit_time':v['exit_time'],'patient_type':v['patient_type']})
  if idx:
   prev=ordered[idx-1]
   links.append({'patient_id':pid,'from_service':prev['service'],'to_service':v['service'],'from_arrival_time':prev['arrival_time'],'to_arrival_time':v['arrival_time'],'previous_exit_time':prev['exit_time'],'overlap_with_previous':bool(prev['exit_time'] and v['arrival_time']<prev['exit_time'])})
write('patient_journeys.csv',['patient_id','step','service','arrival_time','exit_time','patient_type'],journeys)
write('candidate_transitions.csv',['patient_id','from_service','to_service','from_arrival_time','to_arrival_time','previous_exit_time','overlap_with_previous'],links)
summary=[]
for name,n in counts.items():
 subset=[r for r in entries if r['source_file']==name];queues=[r['queue_before'] for r in subset if r['queue_before']!='']; waits=[r['reported_wait_min'] for r in subset if r['reported_wait_min']!='']
 summary.append({'source_file':name,'records':n,'with_arrival_timestamp':sum(bool(r['arrival_time']) for r in subset),'with_wait_metric':len(waits),'mean_reported_wait_min':round(mean(waits),3) if waits else '', 'positive_queue_before':sum(v>0 for v in queues),'max_queue_before':max(queues) if queues else '', 'with_resource':sum(bool(r['resource']) for r in subset)})
write('dataset_audit.csv',list(summary[0]),summary)
report={'total_records':len(entries),'unique_patient_ids':len(by_pat),'file_counts':counts,'with_arrival_time':sum(bool(r['arrival_time']) for r in entries),'missing_arrival_time':sum(not bool(r['arrival_time']) for r in entries),'journeys':len(journeys),'candidate_transitions':len(links),'transition_overlaps':sum(r['overlap_with_previous'] for r in links),'timestamp_parse_issues':invalid[:20],'date_parsing_assumption':'month/day/year (needs confirmation from source metadata)','services':list(counts)}
(OUT/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2)); print('AUDIT',summary)
