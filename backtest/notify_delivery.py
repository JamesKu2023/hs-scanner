"""Notification ledger and local operator protocol, no network receiver or scheduler.
POSIX owner boundary, NOT cryptographic per-bot identity. Other same-uid code is trusted.
Only the parent who actually observed SendToUser's result may invoke receipt commands.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import time
import uuid
from zoneinfo import ZoneInfo

TZ=ZoneInfo('Asia/Shanghai')
HERE=Path(__file__).resolve().parent
DEFAULT_ROOT=HERE/'notify_runtime'
# Engineering parameters, not recognition/trading thresholds. Original HTTP timeout remains 30s.
DEFAULTS=dict(review_deadline_sec=180,parent_deadline_sec=120,max_attempts=3,retry_backoff_sec=30,journal_budget_sec=45)
PARENT_BOT='c51f1c6c-21a4-44f7-818c-81dbc6c83564'

def now():return datetime.now(TZ)
def stamp(t=None):return (t or now()).isoformat(timespec='milliseconds')
def parse(value):
    d=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    return d.replace(tzinfo=TZ) if d.tzinfo is None else d

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,default=str);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def missed_slot_catchup(recovery):
    """True when this evaluation is a missed-slot / catchup-window recovery.

    A still-valid first-seen break must be sendable with a delay mark. Do not
    require only the late_sec flag: scan_mode=catchup_valid_window (clock jump
    or missing cursor) is the same class of catch-up.
    """
    if not recovery:
        return False
    if recovery.get('missed_slot'):
        return True
    return recovery.get('scan_mode')=='catchup_valid_window' or recovery.get('reason') in {
        'startup_catchup_valid_window','oneshot_catchup_valid_window','run_catchup_if_needed',
        'missed_slot_catchup_valid_window',
    }

_STATUS_TAILS=frozenset({
    '观望','观察','可入场','已破位·等回踩','已破位','等回踩',
})

def _row_get(row,*keys):
    nested=row.get('row') if isinstance(row.get('row'),dict) else {}
    spec=row.get('chart_spec') if isinstance(row.get('chart_spec'),dict) else {}
    idx=spec.get('idx_ms') if isinstance(spec.get('idx_ms'),dict) else {}
    for k in keys:
        for src in (row,nested,idx):
            if isinstance(src,dict) and src.get(k) not in (None,''):
                return src.get(k)
    return ''

def _tf_token(row):
    tf=str(_row_get(row,'timeframe','tf') or '15m')
    if row.get('nested_signal') and not tf.startswith('nested-'):
        tf='nested-'+tf
    elif row.get('tier')=='v6' and not str(tf).startswith('v6-'):
        tf='v6-'+tf
    return tf

def _side_token(row):
    side=str(_row_get(row,'side') or '').strip().lower()
    if side in {'long','short'}:
        return side
    sid0=str(row.get('signal_id') or '')
    pattern=str(_row_get(row,'pattern') or '').lower()
    direction=str(_row_get(row,'direction') or '').lower()
    if sid0.startswith('ihs-long') or pattern in {'ihs','ihs_long'} or direction=='long':
        return 'long'
    return 'short'

def _strip_status_suffix(signal_id):
    parts=str(signal_id or '').split('|')
    if len(parts)>=2 and parts[-1] in _STATUS_TAILS:
        return '|'.join(parts[:-1])
    return str(signal_id or '')

def physical_pattern_key(row):
    """Stable identity of one physical H&S / IHS pattern. Dynamic status is excluded."""
    if not isinstance(row,dict):
        return ''
    exchange=str(_row_get(row,'exchange') or 'binance')
    symbol=str(_row_get(row,'symbol') or '')
    tf=_tf_token(row)
    side=_side_token(row)
    h_time=str(_row_get(row,'H_time','H_ms','H') or '')
    tb=str(_row_get(row,'tb','break_i','break_bar_shanghai') or '')
    rs_t=str(_row_get(row,'rs_t','R_time','R') or '')
    if not symbol:
        return _strip_status_suffix(row.get('signal_id') or '')
    prefix='ihs-long|' if side=='long' and (
        str(row.get('signal_id') or '').startswith('ihs-long')
        or str(_row_get(row,'pattern') or '').lower() in {'ihs','ihs_long'}
    ) else ''
    return prefix+'|'.join([exchange,symbol,tf,side,h_time,tb,rs_t])

def sid(row):
    """Physical pattern id. Pre-stamped signal_id values that still carry status are ignored."""
    key=physical_pattern_key(row)
    if key:
        return key
    if row.get('signal_id'):
        return _strip_status_suffix(row['signal_id'])
    tf=row.get('timeframe') or '15m'
    if row.get('nested_signal'):tf='nested-'+tf
    elif row.get('tier')=='v6':tf='v6-'+tf
    return '|'.join([row.get('exchange') or 'binance',str(row.get('symbol') or ''),tf,str(row.get('H_time') or '')])

def eid(row):return 'evt-'+hashlib.sha256(sid(row).encode()).hexdigest()

class Store:
    def __init__(self,root=None):
        self.root=Path(root or DEFAULT_ROOT).resolve()
        self.root.mkdir(mode=0o700,parents=True,exist_ok=True)
        st=self.root.stat()
        # T-76：目录若被其他代码以默认 0755 创建（mkdir parents 不带 mode），本操作员拥有时收紧回 0700。
        if st.st_uid==os.getuid() and stat.S_IMODE(st.st_mode)!=0o700:
            os.chmod(self.root,0o700); st=self.root.stat()
        if st.st_uid!=os.getuid() or stat.S_IMODE(st.st_mode)!=0o700:
            raise PermissionError('ledger root must be owned by local operator and mode 0700')
        self.dbpath=self.root/'delivery.sqlite'
        self.config=dict(DEFAULTS)
        config=self.root/'engineering_config.json'
        if config.exists():self.config.update(json.loads(config.read_text()))
        if any(type(v) not in (int,float) or v<=0 for v in self.config.values()):raise ValueError('invalid engineering config')
        for sub in ['requests','processed','jobs','journal_done']:(self.root/sub).mkdir(mode=0o700,exist_ok=True)
        with self.db() as c:
            c.execute('CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, body TEXT NOT NULL)')
            c.execute('CREATE TABLE IF NOT EXISTS batches(id TEXT PRIMARY KEY, body TEXT NOT NULL)')
            c.execute('CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY, body TEXT NOT NULL)')
        os.chmod(self.dbpath,0o600)

    @contextmanager
    def db(self):
        c=sqlite3.connect(self.dbpath,timeout=10)
        c.execute('PRAGMA synchronous=FULL')
        try:c.execute('BEGIN IMMEDIATE');yield c;c.commit()
        except BaseException:c.rollback();raise
        finally:c.close()

    def get(self,c,table,key):
        r=c.execute(f'SELECT body FROM {table} WHERE id=?',(key,)).fetchone()
        return json.loads(r[0]) if r else None
    def put(self,c,table,e):c.execute(f'INSERT OR REPLACE INTO {table} VALUES(?,?)',(e['id'],json.dumps(e,ensure_ascii=False,default=str)))
    def audit(self,c,action,**kw):
        c.execute('INSERT INTO audit(body) VALUES(?)',(json.dumps(dict(at=stamp(),action=action,operator_uid=os.getuid(),pid=os.getpid(),**kw),ensure_ascii=False,default=str),))
    def event(self,key):
        with self.db() as c:return self.get(c,'events',key)
    def status(self):
        with self.db() as c:
            return dict(events=[json.loads(r[0]) for r in c.execute('SELECT body FROM events')],batches=[json.loads(r[0]) for r in c.execute('SELECT body FROM batches')])

    def eligible(self,row,legacy_key,pushed,recovery=None,t=None):
        t=t or now();key=eid(row)
        with self.db() as c:
            e=self.get(c,'events',key)
            if e:
                # Anti-resend: rows already written as delayed_reconcile before this
                # change (incl. 2026-11-29 OKX MMT/LTC) stay there and are never
                # auto-promoted to ready.
                if e['state']=='delayed_reconcile':
                    return False
                if e['state'] in {'ready','blocked','retry_ready'}:
                    expiry=e.get('row',{}).get('valid_until_shanghai') or row.get('valid_until_shanghai')
                    if expiry:
                        try:
                            if parse(expiry)<=t:
                                e.update(state='expired',reason='existing_validity_expired');self.put(c,'events',e)
                                return False
                        except ValueError:
                            pass
                    if missed_slot_catchup(recovery):
                        # Do not downgrade a still-valid sendable row. Only mark delay.
                        e['delivery_delay']='missed_slot_catchup'
                        self.put(c,'events',e)
                    return e.get('attempts',0)<self.config['max_attempts']
                return False
            # Pre-break 观望 never enters the sendable set.
            if row.get('status')=='观望':
                return False
            state='ready';reason=None;delivery_delay=None
            expiry=row.get('valid_until_shanghai')
            if expiry:
                try:
                    if parse(expiry)<=t:state,reason='expired','existing_validity_expired'
                except ValueError:state,reason='needs_reconcile','invalid_existing_expiry'
            if missed_slot_catchup(recovery) and state=='ready':
                # Still-valid first-seen break during missed-slot catchup is sendable
                # with a delay mark. Must not be written as never-sent delayed_reconcile.
                reason='missed_slot_catchup_still_valid'
                delivery_delay='missed_slot_catchup'
            if legacy_key in pushed:
                state,reason='legacy_unknown','legacy_pushed_is_not_receipt'
                delivery_delay=None
            structure=sid(row)
            related=[json.loads(r[0]) for r in c.execute('SELECT body FROM events')]
            related=[v for v in related if v.get('structure')==structure]
            legacy_related=any(str(k).endswith('|'+str(row.get('H_time'))) and v.get('symbol')==row.get('symbol') and (v.get('exchange') or 'binance')==(row.get('exchange') or 'binance') for k,v in pushed.items() if isinstance(v,dict))
            # Phase followup always requires explicit substantive review at parent boundary.
            e=dict(id=key,signal_id=sid(row),structure=structure,phase=row.get('status'),row=row,
                   state=state,reason=reason,attempts=0,created_at=stamp(t),legacy_key=legacy_key,
                   legacy_record=pushed.get(legacy_key),first_structure_disclosure=not related and not legacy_related,
                   requires_substantive_review=bool(related) or legacy_related,receipt=None)
            if delivery_delay:
                e['delivery_delay']=delivery_delay
            self.put(c,'events',e);self.audit(c,'candidate_staged',event_id=key,state=state,reason=reason)
            return state=='ready'

    def begin(self,payload,t=None):
        t=t or now();rows=payload.get('signals') or []
        with self.db() as c:
            events=[]
            if rows:
                for row in rows:
                    e=self.get(c,'events',eid(row))
                    if not e:
                        # Direct calls from old notice/test path still get a durable identity.
                        e=dict(id=eid(row),signal_id=sid(row),structure=sid(row),row=row,phase=row.get('status'),state='ready',attempts=0,created_at=stamp(t),receipt=None,requires_substantive_review=False,first_structure_disclosure=True)
                    if e['state'] not in {'ready','blocked','retry_ready'}:continue
                    expiry=e.get('row',{}).get('valid_until_shanghai')
                    if expiry and parse(expiry)<=t:
                        e['state']='expired';self.put(c,'events',e);continue
                    if e['attempts']>=self.config['max_attempts']:
                        e['state']='needs_operator';self.put(c,'events',e);continue
                    events.append(e)
            else:
                # Kind/date for breaker; a test ALWAYS supplies unique test_notification_id.
                unique=payload.get('test_notification_id') or (str(payload.get('kind'))+'|'+t.strftime('%Y-%m-%d'))
                key='evt-'+hashlib.sha256(unique.encode()).hexdigest();e=self.get(c,'events',key)
                if e is None:e=dict(id=key,state='ready',attempts=0,row={},phase='link_test' if payload.get('test') else 'notice',created_at=stamp(t),receipt=None,requires_substantive_review=False,first_structure_disclosure=True)
                if e['state'] in {'ready','blocked','retry_ready'} and e['attempts']<self.config['max_attempts']:events=[e]
            if not events:return None
            bid=payload.get('test_notification_id') or 'notification-'+uuid.uuid4().hex
            batch=dict(id=bid,event_ids=[e['id'] for e in events],state='submitting',created_at=stamp(t),payload=payload,review=None,intent=None,receipt=None)
            for e in events:
                e.update(state='submitting',attempts=e['attempts']+1,batch_id=bid,updated_at=stamp(t));self.put(c,'events',e)
            self.put(c,'batches',batch);self.audit(c,'submit_intent',notification_id=bid,event_ids=batch['event_ids'])
            return batch

    def attach_payload(self,bid,payload):
        with self.db() as c:
            b=self.get(c,'batches',bid);b['payload']=payload;self.put(c,'batches',b)

    def finish(self,bid,status,style,excerpt,t=None):
        t=t or now()
        with self.db() as c:
            b=self.get(c,'batches',bid)
            if 200<=status<300:state='accepted'
            elif style in {'disabled','no-key','no-url'}:state='blocked'
            else:state='unknown'
            b.update(state=state,updated_at=stamp(t),http_status=status)
            try:b['run_uuid']=json.loads(excerpt).get('runUuid')
            except (ValueError,AttributeError):pass
            self.put(c,'batches',b)
            for key in b['event_ids']:
                e=self.get(c,'events',key);e.update(state=state,updated_at=stamp(t))
                if state=='blocked':e['attempts']-=1
                self.put(c,'events',e)
            self.audit(c,'transport_result_not_delivery',notification_id=bid,state=state,http_status=status)

    def enqueue_candidate(self,payload,t=None):
        """Record a candidate for review -> send-intent -> ack, with no transport.

        Does not POST, does not SendToUser, does not ack, and does not mark delivered.
        Same event is recorded only once. HTTP 200 is not involved and is not delivery.
        """
        t=t or now();rows=payload.get('signals') or []
        with self.db() as c:
            events=[]
            if not rows:
                return None
            for row in rows:
                key=row.get('event_id') or eid(row)
                e=self.get(c,'events',key)
                if e:
                    # Same ticket + same conclusion only once; do not re-queue.
                    continue
                e=dict(id=key,signal_id=sid(row),structure=sid(row),row=row,
                       phase=row.get('kind') or row.get('status') or 'adverse_in_position_alert',
                       state='candidate_review_not_delivery',attempts=0,created_at=stamp(t),
                       receipt=None,requires_substantive_review=False,first_structure_disclosure=True,
                       no_transport=True)
                events.append(e)
            if not events:return None
            bid=payload.get('notification_id') or 'notification-'+uuid.uuid4().hex
            batch=dict(id=bid,event_ids=[e['id'] for e in events],state='candidate_review_not_delivery',
                       created_at=stamp(t),payload=payload,review=None,intent=None,receipt=None,
                       http_status=None,transport='none',delivery_status='candidate_review_not_delivery')
            for e in events:
                e.update(batch_id=bid,updated_at=stamp(t));self.put(c,'events',e)
            self.put(c,'batches',batch)
            self.audit(c,'candidate_recorded_no_transport',notification_id=bid,event_ids=batch['event_ids'])
            return batch

    def recover(self,t=None,startup=False):
        t=t or now()
        with self.db() as c:
            for raw in c.execute('SELECT body FROM batches').fetchall():
                b=json.loads(raw[0]);old=b['state'];s=old
                if startup and old in {'submitting','parent_sending'}:s='unknown'
                elif old=='accepted' and (t-parse(b['updated_at'])).total_seconds()>self.config['review_deadline_sec']:s='review_timeout'
                elif old=='parent_pending' and (t-parse(b['updated_at'])).total_seconds()>self.config['parent_deadline_sec']:s='unknown'
                if old==s:continue
                b.update(state=s,updated_at=stamp(t));self.put(c,'batches',b)
                for key in b['event_ids']:
                    e=self.get(c,'events',key)
                    if e['state']!='delivered':e.update(state=s,updated_at=stamp(t));self.put(c,'events',e)
                self.audit(c,'recovery_requires_reconcile',notification_id=b['id'],previous=old,state=s)

    def review(self,bid,decision,evidence,substantive=False):
        if decision not in {'confirmed','rejected','failed'} or not evidence:raise ValueError('decision and evidence required')
        with self.db() as c:
            b=self.get(c,'batches',bid)
            if not b or b['state'] not in {'accepted','review_timeout','candidate_review_not_delivery'}:raise ValueError('batch not awaiting review')
            if decision=='confirmed':
                for key in b['event_ids']:
                    if self.get(c,'events',key).get('requires_substantive_review') and not substantive:raise ValueError('substantive new phase confirmation required')
            state={'confirmed':'parent_pending','rejected':'rejected','failed':'review_failed'}[decision]
            b.update(state=state,updated_at=stamp(),review=dict(decision=decision,evidence=evidence,substantive=substantive));self.put(c,'batches',b)
            for key in b['event_ids']:
                e=self.get(c,'events',key);e.update(state=state,updated_at=stamp());self.put(c,'events',e)
            self.audit(c,'local_operator_review',notification_id=bid,decision=decision,evidence=evidence)

    def intent(self,bid,target,evidence):
        if target!=PARENT_BOT or not evidence:raise ValueError('only designated parent chat and evidence allowed')
        with self.db() as c:
            b=self.get(c,'batches',bid)
            if not b or b['state']!='parent_pending' or b['review']['decision']!='confirmed':raise ValueError('confirmed review required')
            for key in b['event_ids']:
                e=self.get(c,'events',key);expiry=e.get('row',{}).get('valid_until_shanghai')
                if expiry and parse(expiry)<=now():raise ValueError('expired; do not send a trading notification')
            iid='intent-'+uuid.uuid4().hex;b.update(state='parent_sending',updated_at=stamp(),intent=dict(id=iid,target=target,evidence=evidence,created_at=stamp()))
            self.put(c,'batches',b)
            for key in b['event_ids']:
                e=self.get(c,'events',key);e.update(state='parent_sending',updated_at=stamp());self.put(c,'events',e)
            self.audit(c,'local_operator_parent_send_intent',notification_id=bid,intent_id=iid,target=target,evidence=evidence)
            return iid

    def ack(self,bid,intent_id,message_id,observed_at,precision,evidence):
        # No caller-supplied 'trusted' flag. This is an explicit same-uid operator command,
        # whose one-use request and source evidence are preserved, NOT per-bot cryptographic proof.
        if not all([bid,intent_id,message_id,observed_at,precision,evidence]):raise ValueError('complete receipt required')
        dt=datetime.fromisoformat(observed_at.replace('Z','+00:00'))
        if dt.tzinfo is None or precision not in {'minute','second','millisecond'}:raise ValueError('timezone and precision required')
        if precision=='minute' and (dt.second or dt.microsecond):raise ValueError('do not invent seconds')
        if precision=='second' and dt.microsecond:raise ValueError('do not invent subseconds')
        if precision=='millisecond' and dt.microsecond%1000:raise ValueError('excess timestamp precision')
        request=dict(notification_id=bid,intent_id=intent_id,message_id=message_id,observed_at=observed_at,time_precision=precision,evidence_ref=evidence,target_chat=PARENT_BOT)
        path=self.root/'requests'/('receipt-'+uuid.uuid4().hex+'.json');atomic(path,request)
        st=path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or stat.S_IMODE(st.st_mode)!=0o600 or st.st_nlink!=1:raise PermissionError('unsafe local request file')
        with self.db() as c:
            b=self.get(c,'batches',bid)
            if not b:raise ValueError('unknown notification_id')
            if b['state']=='delivered':
                if b['receipt']!=request:raise ValueError('conflicting receipt')
                self.audit(c,'duplicate_receipt',notification_id=bid)
            else:
                if b['state'] not in {'parent_sending','unknown'} or not b.get('intent') or b['intent']['id']!=intent_id or not b.get('review') or b['review']['decision']!='confirmed':raise ValueError('matching reviewed send intent required')
                gran={'minute':60,'second':1,'millisecond':.001}[precision]
                if dt+timedelta(seconds=gran)<=parse(b['created_at']):raise ValueError('receipt predates event')
                for raw in c.execute('SELECT body FROM batches WHERE id<>?',(bid,)):
                    receipt=json.loads(raw[0]).get('receipt')
                    if receipt and receipt['message_id']==message_id:raise ValueError('message_id already bound to another batch')
                b.update(state='delivered',receipt=request,updated_at=stamp());self.put(c,'batches',b)
                for key in b['event_ids']:
                    e=self.get(c,'events',key);e.update(state='delivered',receipt=request,updated_at=stamp());self.put(c,'events',e)
                self.audit(c,'operator_attested_real_parent_receipt',notification_id=bid,message_id=message_id,request_file=path.name,request_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),evidence_ref=evidence)
        os.replace(path,self.root/'processed'/path.name)
        return dict(state='delivered',notification_id=bid,message_id=message_id,authority='local_operator_attests_parent_observed_SendToUser',device_read=False)

    def failure(self,bid,outcome,evidence):
        if outcome not in {'review_failed','parent_unreachable','send_failed','unknown'} or not evidence:raise ValueError('outcome/evidence required')
        with self.db() as c:
            b=self.get(c,'batches',bid)
            if not b or b['state'] in {'delivered','rejected'}:raise ValueError('cannot overwrite final state')
            b.update(state=outcome,updated_at=stamp(),failure_evidence=evidence);self.put(c,'batches',b)
            for key in b['event_ids']:
                e=self.get(c,'events',key);e.update(state=outcome,updated_at=stamp());self.put(c,'events',e)
            self.audit(c,'explicit_failure',notification_id=bid,outcome=outcome,evidence=evidence)

    def retry(self,bid,not_sent_evidence,t=None):
        t=t or now()
        if not not_sent_evidence:raise ValueError('real parent reconciliation evidence required')
        with self.db() as c:
            b=self.get(c,'batches',bid)
            if not b or b['state'] not in {'unknown','review_timeout','review_failed','parent_unreachable','send_failed'}:raise ValueError('not retryable')
            if (t-parse(b['updated_at'])).total_seconds()<self.config['retry_backoff_sec']:raise ValueError('engineering backoff not elapsed')
            for key in b['event_ids']:
                e=self.get(c,'events',key);expiry=e.get('row',{}).get('valid_until_shanghai')
                if expiry and parse(expiry)<=t:e['state']='expired'
                elif e['attempts']>=self.config['max_attempts']:e['state']='needs_operator'
                else:e['state']='retry_ready'
                e['updated_at']=stamp(t);self.put(c,'events',e)
            b.update(state='reconciled_not_sent',updated_at=stamp(t));self.put(c,'batches',b)
            self.audit(c,'operator_reconciled_not_sent_retry_authorized',notification_id=bid,evidence=not_sent_evidence)

@contextmanager
def timed(log,name,wall=time.time,mono=time.monotonic):
    w,m=wall(),mono()
    try:yield
    finally:
        w1,m1=wall(),mono();log('stage_timing='+json.dumps(dict(stage=name,wall_epoch_start=w,wall_epoch_end=w1,wall_seconds=w1-w,monotonic_seconds=m1-m,wall_minus_mono_seconds=(w1-w)-(m1-m)),default=str))

def queue_journal(store,data,paths,book):
    atomic(store.root/'jobs'/(book+'.json'),dict(data=data,paths={k:str(v) for k,v in asdict(paths).items()},book=book,queued_at=stamp()))
    return {'deferred':True,'book':book,'trades':[]}

def drain_journals(store):
    import paper_journal
    for path in sorted((store.root/'jobs').glob('*.json')):
        job=json.loads(path.read_text());paths=paper_journal.JournalPaths(**{k:Path(v) for k,v in job['paths'].items()})
        journal=paper_journal.update_from_scan(job['data'],paths=paths,book=job['book'])
        print(paper_journal.journal_log_line(journal),flush=True)
        os.replace(path,store.root/'journal_done'/(path.stem+'-'+uuid.uuid4().hex+'.json'))

def flush_journals(store,log):
    if not any((store.root/'jobs').glob('*.json')):return
    try:
        with timed(log,'noncritical_journal_worker_after_all_notifications'):
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--root',str(store.root),'drain-journals'],timeout=store.config['journal_budget_sec'])
        if result.returncode:log(f'noncritical journal worker rc={result.returncode}; jobs retained/coalesced next cycle')
    except subprocess.TimeoutExpired:
        log(f'noncritical journal worker exceeded engineering {store.config["journal_budget_sec"]}s budget; killed child, pending jobs retained; NOT a host-pause fix')

def cli():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=DEFAULT_ROOT);sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('status');sub.add_parser('drain-journals')
    q=sub.add_parser('review');q.add_argument('notification_id');q.add_argument('--decision',choices=['confirmed','rejected','failed'],required=True);q.add_argument('--evidence',required=True);q.add_argument('--substantive',action='store_true')
    q=sub.add_parser('send-intent');q.add_argument('notification_id');q.add_argument('--target',default=PARENT_BOT);q.add_argument('--evidence',required=True)
    q=sub.add_parser('ack');q.add_argument('notification_id');q.add_argument('--intent-id',required=True);q.add_argument('--message-id',required=True);q.add_argument('--observed-at',required=True);q.add_argument('--precision',choices=['minute','second','millisecond'],required=True);q.add_argument('--evidence',required=True)
    q=sub.add_parser('failure');q.add_argument('notification_id');q.add_argument('--outcome',choices=['review_failed','parent_unreachable','send_failed','unknown'],required=True);q.add_argument('--evidence',required=True)
    q=sub.add_parser('retry');q.add_argument('notification_id');q.add_argument('--not-sent-evidence',required=True)
    a=p.parse_args();s=Store(a.root)
    if a.cmd=='status':result=s.status()
    elif a.cmd=='review':s.review(a.notification_id,a.decision,a.evidence,a.substantive);result={'recorded':True}
    elif a.cmd=='send-intent':result={'intent_id':s.intent(a.notification_id,a.target,a.evidence),'send_performed':False}
    elif a.cmd=='ack':result=s.ack(a.notification_id,a.intent_id,a.message_id,a.observed_at,a.precision,a.evidence)
    elif a.cmd=='failure':s.failure(a.notification_id,a.outcome,a.evidence);result={'recorded':True}
    elif a.cmd=='retry':s.retry(a.notification_id,a.not_sent_evidence);result={'authorized':True,'send_performed':False}
    else:drain_journals(s);result={'drained':True}
    print(json.dumps(result,ensure_ascii=False,default=str))
if __name__=='__main__':cli()
