"""Shared GitHub append-only delivery claims, opt-in only.
Production activation requires a dedicated state branch and repository-scoped
contents-write token. Never logs or stores credentials or signal contents.
"""
from __future__ import annotations
import base64
import re

class GitHubDeliveryClaims:
    def __init__(self, *, repo: str, branch: str, token: str, request=None):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",repo): raise ValueError("invalid repo")
        if branch!="signal-delivery-claims": raise ValueError("dedicated state branch required")
        if not token: raise ValueError("missing state credential")
        if request is None:
            import requests
            request=requests.request
        self.request=request; self.repo=repo; self.branch=branch
        self.headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"}

    def _put(self,key,status):
        if not re.fullmatch(r"[0-9a-f]{64}",key): raise ValueError("invalid claim key")
        if status not in ("claimed","delivered"): raise ValueError("invalid state")
        url=f"https://api.github.com/repos/{self.repo}/contents/claims/{key[:2]}/{key}.{status}"
        marker=f"v1:{key}:{status}\n"
        content=base64.b64encode(marker.encode()).decode()
        try:
            r=self.request("PUT",url,headers=self.headers,json={"message":f"delivery {status} {key[:12]}", "content":content,"branch":self.branch},timeout=15)
            if r.status_code==201: return True
            if r.status_code in (409,422):
                # Only an actual matching existing claim is a duplicate. Other
                # conflicts or branch/auth failures block sending, not bypass it.
                verify=self.request("GET",url,headers=self.headers,params={"ref":self.branch},timeout=15)
                if verify.status_code==200:
                    d=verify.json()
                    if d.get("encoding")=="base64" and base64.b64decode(d.get("content","")).decode()==marker: return False
        except Exception:
            raise RuntimeError("shared delivery claim uncertain; suppress send and reconcile") from None
        raise RuntimeError("shared delivery claim not confirmed; suppress send and reconcile")
    def claim(self,key): return self._put(key,"claimed")
    def delivered(self,key): self._put(key,"delivered")
