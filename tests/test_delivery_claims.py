import unittest
import threading
from concurrent.futures import ThreadPoolExecutor
from delivery_claims import GitHubDeliveryClaims
from market_signals import deliver_once

class Response:
    def __init__(self,status_code,body=None): self.status_code=status_code; self.body=body or {}
    def json(self): return self.body

class FakeSharedGitHub:
    def __init__(self): self.files={}; self.lock=threading.Lock()
    def __call__(self,method,url,**kwargs):
        with self.lock:
            if method=="PUT":
                if url in self.files:return Response(422)
                self.files[url]=kwargs["json"]["content"];return Response(201)
            return Response(200,{"encoding":"base64","content":self.files[url]}) if url in self.files else Response(404)

class TestSharedClaims(unittest.TestCase):
    def store(self,request):return GitHubDeliveryClaims(repo="owner/repo",branch="signal-delivery-claims",token="test-token",request=request)
    def test_concurrent_claims_across_instances(self):
        backend=FakeSharedGitHub(); key="a"*64
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sum(pool.map(lambda _:self.store(backend).claim(key),range(20))),1)
        self.assertFalse(self.store(backend).claim(key))
        self.store(backend).delivered(key); self.store(backend).delivered(key)
        self.assertEqual(len(backend.files),2)
    def test_fail_closed_and_uncertain_send(self):
        key="b"*64
        def forbidden(*a,**k):return Response(403)
        with self.assertRaises(RuntimeError):deliver_once(self.store(forbidden),key,("test",{}),lambda *a:self.fail("must not send"))
        backend=FakeSharedGitHub(); sent=[]
        self.assertEqual(deliver_once(self.store(backend),key,("test",{}),lambda *a:sent.append(a) or False),"needs_reconciliation")
        self.assertEqual(deliver_once(self.store(backend),key,("test",{}),lambda *a:self.fail("duplicate")),"duplicate")
        self.assertEqual(len(sent),1)
    def test_wrong_conflict_not_duplicate(self):
        def unavailable(method,*a,**k):return Response(409 if method=="PUT" else 404)
        with self.assertRaises(RuntimeError):self.store(unavailable).claim("c"*64)

if __name__=="__main__": unittest.main()
