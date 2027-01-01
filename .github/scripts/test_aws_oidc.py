#!/usr/bin/env python3
import datetime
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
BEARER = 'synthetic-bearer-secret'
JWT = 'synthetic-web-identity-token'
ROLE = 'arn:aws:iam::123456789012:role/test'


class Service(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, content_type='application/xml'):
        data = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def capture_argv(self):
        for path in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                args = path.read_bytes().replace(b'\0', b' ')
                if (b'curl ' in args or b'aws ' in args) and (BEARER.encode() in args or JWT.encode() in args):
                    self.server.leaked = True
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                pass

    def do_GET(self):
        if self.path.startswith('/oidc'):
            self.capture_argv()
            self.server.oidc.append(self.headers.get('Authorization'))
            self.send(self.server.oidc_status, self.server.oidc_body, 'application/json')
        else:
            self.server.s3.append(('list', self.headers.get('Authorization', ''), self.headers.get('X-Amz-Security-Token')))
            self.send(200, '<?xml version="1.0"?><ListBucketResult><Name>docs.sciml.ai</Name><IsTruncated>false</IsTruncated></ListBucketResult>')

    def do_POST(self):
        self.capture_argv()
        body = self.rfile.read(int(self.headers['Content-Length'])).decode()
        values = parse_qs(body)
        self.server.sts.append(values)
        n = len(self.server.sts)
        expiry = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=60 if self.server.s3 else 5)
        expiration = expiry.strftime('%Y-%m-%dT%H:%M:%SZ')
        self.send(200, f'''<AssumeRoleWithWebIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><AssumeRoleWithWebIdentityResult><Credentials><AccessKeyId>ROLEKEY{n:010}</AccessKeyId><SecretAccessKey>secret{n}</SecretAccessKey><SessionToken>session{n}</SessionToken><Expiration>{expiration}</Expiration></Credentials><SubjectFromWebIdentityToken>test</SubjectFromWebIdentityToken><AssumedRoleUser><Arn>{ROLE}</Arn><AssumedRoleId>test:test</AssumedRoleId></AssumedRoleUser><Provider>test</Provider><Audience>test</Audience></AssumeRoleWithWebIdentityResult><ResponseMetadata><RequestId>test</RequestId></ResponseMetadata></AssumeRoleWithWebIdentityResponse>''')

    def do_PUT(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.server.s3.append(('put', self.headers.get('Authorization', ''), self.headers.get('X-Amz-Security-Token')))
        self.send(200, '')


class OIDCTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Service)
        self.server.oidc = []
        self.server.sts = []
        self.server.s3 = []
        self.server.leaked = False
        self.server.oidc_status = 200
        self.server.oidc_body = json.dumps({'value': JWT})
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        endpoint = f'http://127.0.0.1:{self.server.server_port}'
        self.env = os.environ.copy()
        for key in list(self.env):
            if key.startswith('AWS_') or key.lower().endswith('_proxy'):
                self.env.pop(key)
        self.env.update(ACTIONS_ID_TOKEN_REQUEST_TOKEN=BEARER,
                        ACTIONS_ID_TOKEN_REQUEST_URL=endpoint + '/oidc?test=1',
                        AWS_ROLE_ARN=ROLE, AWS_REGION='us-east-1', AWS_DEFAULT_REGION='us-east-1',
                        AWS_EC2_METADATA_DISABLED='true', AWS_ENDPOINT_URL_STS=endpoint,
                        AWS_ENDPOINT_URL_S3=endpoint, HOME=self.temp.name,
                        GITHUB_WORKSPACE=str(ROOT), RUNNER_TEMP=self.temp.name)

    def helper(self):
        return subprocess.run(['bash', str(ROOT / '.github/scripts/aws_oidc_credentials.sh')], env=self.env, text=True, capture_output=True)

    def test_helper_authentication_and_redaction(self):
        for body in (json.dumps({'value': JWT}), json.dumps({'value': JWT}, indent=2)):
            with self.subTest(body=body):
                self.server.oidc_body = body
                result = self.helper()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)['Version'], 1)
                self.assertEqual(self.server.oidc[-1], 'bearer ' + BEARER)
                self.assertEqual(self.server.sts[-1]['WebIdentityToken'], [JWT])
                self.assertFalse(self.server.leaked)

    def test_bad_oidc_response_stops_before_sts(self):
        for status, body in ((200, '{}'), (200, '{'), (200, '{"value":""}'), (200, '{"value":123}'), (503, '{}')):
            with self.subTest(status=status, body=body):
                self.server.oidc_status, self.server.oidc_body = status, body
                before = len(self.server.sts)
                self.assertNotEqual(self.helper().returncode, 0)
                self.assertEqual(len(self.server.sts), before)

    def deploy(self):
        workflow = (ROOT / '.github/workflows/Documentation.yml').read_text()
        block = workflow.split('      - name: "Deploy to S3"', 1)[1].split('        run: |\n', 1)[1]
        block = '\n'.join(line[10:] for line in block.splitlines() if line.startswith('          '))
        build = Path(self.temp.name) / 'docs/build'
        build.mkdir(parents=True, exist_ok=True)
        (build / 'index.html').write_text('test')
        return subprocess.run(['bash', '-euo', 'pipefail', '-c', block], cwd=self.temp.name, env=self.env, text=True, capture_output=True)

    def test_deploy_uses_role_despite_ambient_credentials_and_refreshes(self):
        for mode in ('environment', 'shared'):
            with self.subTest(mode=mode):
                self.server.oidc.clear()
                self.server.sts.clear()
                self.server.s3.clear()
                self.env.pop('AWS_ACCESS_KEY_ID', None)
                self.env.pop('AWS_SECRET_ACCESS_KEY', None)
                creds = Path(self.temp.name) / 'credentials'
                creds.write_text('[default]\naws_access_key_id = SHAREDKEY\naws_secret_access_key = sharedsecret\n[sciml-docs-deploy]\naws_access_key_id = SHAREDKEY\naws_secret_access_key = sharedsecret\n')
                self.env['AWS_SHARED_CREDENTIALS_FILE'] = str(creds)
                self.env['AWS_PROFILE'] = 'default'
                if mode == 'environment':
                    self.env.update(AWS_ACCESS_KEY_ID='ENVIRONMENTKEY', AWS_SECRET_ACCESS_KEY='environmentsecret')
                result = self.deploy()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertGreaterEqual(len(self.server.sts), 2)
                self.assertEqual(len(self.server.oidc), len(self.server.sts))
                self.assertTrue(all(x['WebIdentityToken'] == [JWT] for x in self.server.sts))
                self.assertEqual([x[0] for x in self.server.s3], ['list', 'put'])
                keys = [re.search(r'Credential=(ROLEKEY\d+)/', request[1]).group(1) for request in self.server.s3]
                self.assertNotEqual(*keys)
                for key, request in zip(keys, self.server.s3):
                    self.assertEqual(request[2], 'session' + str(int(key.removeprefix('ROLEKEY'))))
                self.assertFalse(self.server.leaked)

    def test_deploy_fails_when_oidc_fails_with_ambient_credentials(self):
        self.server.oidc_status = 503
        creds = Path(self.temp.name) / 'credentials'
        creds.write_text('[sciml-docs-deploy]\naws_access_key_id = SHAREDKEY\naws_secret_access_key = sharedsecret\n')
        self.env['AWS_SHARED_CREDENTIALS_FILE'] = str(creds)
        self.env.update(AWS_ACCESS_KEY_ID='ENVIRONMENTKEY', AWS_SECRET_ACCESS_KEY='environmentsecret')
        result = self.deploy()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(self.server.oidc)
        self.assertFalse(self.server.sts)
        self.assertFalse(self.server.s3)


if __name__ == '__main__':
    unittest.main()
