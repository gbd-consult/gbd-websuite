"""WSGI requester and responder based on Werkzeug."""

from typing import cast

import gzip
import io
import os
import re
import urllib.parse

import werkzeug.formparser
import werkzeug.utils
import werkzeug.wrappers
import werkzeug.wsgi

import gws
import gws.lib.jsonx
import gws.lib.mime
import gws.lib.net
import gws.lib.vendor.umsgpack as umsgpack

from . import error


class Responder(gws.WebResponder):
    """Web responder that wraps a Werkzeug response."""

    def __init__(self, **kwargs):
        """Create a responder.

        Args:
            **kwargs: Either ``wz``, an existing Werkzeug response, or arguments for a new ``werkzeug.wrappers.Response``.
        """
        if 'wz' in kwargs:
            self._wz = kwargs['wz']
        else:
            self._wz = werkzeug.wrappers.Response(**kwargs)
        self.status = self._wz.status_code

    def __repr__(self):
        return f'<Responder {self._wz}>'

    def send_response(self, environ, start_response):
        return self._wz(environ, start_response)

    def set_cookie(self, key, value, **kwargs):
        self._wz.set_cookie(key, value, **kwargs)

    def delete_cookie(self, key, **kwargs):
        self._wz.delete_cookie(key, **kwargs)

    def add_header(self, key, value, keep_existing=False):
        if keep_existing and key in self._wz.headers:
            return
        self._wz.headers.set(key, value)

    def add_headers(self, headers, keep_existing=False):
        for key, value in headers.items():
            self.add_header(key, value, keep_existing=keep_existing)

    def set_status(self, status):
        self._wz.status_code = int(status)
        self.status = self._wz.status_code

    def set_body(self, body):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self._wz.set_data(body)


class Requester(gws.WebRequester):
    """Web requester that wraps a Werkzeug request."""

    _STRUCT_JSON = 'json'
    _STRUCT_MSGPACK = 'msgpack'

    _struct_mime = {
        _STRUCT_JSON: gws.lib.mime.JSON,
        _STRUCT_MSGPACK: gws.lib.mime.MSGPACK,
    }

    def __init__(self, root: gws.Root, environ: dict, site: gws.WebSite, **kwargs):
        """Create a requester.

        The user is the guest user until a session is set. POST requests with a
        form content type are form requests, POST requests with a JSON or
        MessagePack body are API requests.

        Args:
            root: Object tree root.
            environ: WSGI environment.
            site: Web site the request is processed for.
            **kwargs: ``wz``, an existing Werkzeug request to use instead of creating one.
        """
        if 'wz' in kwargs:
            self._wz = kwargs['wz']
        else:
            self._wz = werkzeug.wrappers.Request(environ)

        # this is also set in nginx (see server/ini), but we need this for unzipping (see data() below)
        self.maxContentLength = int(root.app.cfg('server.web.maxRequestLength') or 1) * 1024 * 1024
        self._wz.max_content_length = self.maxContentLength

        self.root = root
        self.site = site

        self.environ = self._wz.environ
        self.method = cast(gws.RequestMethod, self._wz.method.upper())

        self.scheme = 'http'
        self.host = ''
        self.port = 0
        self.ip = self.environ.get('REMOTE_ADDR', '')
        self.isSecure = False

        self.session = root.app.authMgr.guestSession
        self.user = root.app.authMgr.guestUser

        self.isGet = self.method == gws.RequestMethod.GET
        self.isPost = self.method == gws.RequestMethod.POST
        self.isForm = False
        self.isApi = False

        self.structInput = None
        self.structOutput = None

        self.contentTypeHeader = self.header('content-type', '').lower().split(';')[0].strip()
        self.contentType = gws.lib.mime.get(self.contentTypeHeader) or gws.lib.mime.BIN

        if self.isPost:
            if self.contentTypeHeader == gws.lib.mime.FORM or self.contentTypeHeader == gws.lib.mime.MULTIPART:
                self.isForm = True
            else:
                self.structInput = self._struct_type(self.contentTypeHeader)
                if self.structInput:
                    self.isApi = True
                    self.structOutput = self._struct_type(self.header('accept')) or self.structInput

        self._parsed_params = {}
        self._parsed_params_lc = {}
        self._parsed_query_params = {}
        self._parsed_struct = {}
        self._parsed_command = ''
        self._parsed_path = ''
        self._parsed = False
        self._raw_post_data = None
        self._uid = gws.u.mstime()

        if self.root.app.developer_option('request.log_all'):
            u = {
                'method': self.method,
                'path': self._wz.path,
                'query': self._wz.query_string,
                'headers': self._wz.headers,
                'environ': self._wz.environ,
            }
            gws.u.write_debug_file(f'request_{self._uid}', ''.join(f'{k}={v!r}\n' for k, v in u.items()))

    def __repr__(self):
        return f'<Requester {self._wz}>'

    def parse(self):
        self._parse()

    def params(self):
        self._parse()
        return self._parsed_params

    def query_params(self):
        self._parse()
        return self._parsed_query_params

    def path(self):
        self._parse()
        return self._parsed_path

    def struct(self):
        self._parse()
        return self._parsed_struct

    def command(self):
        self._parse()
        return self._parsed_command

    def data(self):
        if not self.isPost:
            return b''

        if self._raw_post_data is not None:
            return self._raw_post_data

        cl = self.header('content-length')
        if not cl:
            self._raw_post_data = b''
            return self._raw_post_data
        try:
            cl = int(cl)
        except ValueError as exc:
            raise error.BadRequest('invalid content-length header') from exc
        if cl == 0:
            self._raw_post_data = b''
            return self._raw_post_data
        if cl > self.maxContentLength:
            raise error.RequestEntityTooLarge(f'content-length header too large: {cl}')

        data = self._wz.get_data(as_text=False, cache=False, parse_form_data=False)

        if self.root.app.developer_option('request.log_all'):
            gws.u.write_debug_file(f'request_{self._uid}.data', data)

        if self.header('content-encoding') == 'gzip':
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as fp:
                    data = fp.read(self.maxContentLength)
            except OSError as exc:
                raise error.BadRequest('gzip data error') from exc

        self._raw_post_data = data
        return data

    def text(self):
        data = self.data()
        if not data:
            return ''

        charset = self._wz.mimetype_params.get('charset', 'utf-8')
        try:
            return data.decode(encoding=charset, errors='strict')
        except UnicodeDecodeError as exc:
            raise error.BadRequest('text data decoding error') from exc

    def form(self):
        if not self.isForm:
            return []
        data = self.data()
        if not data:
            return []

        try:
            stream = io.BytesIO(data)
            opts = self._wz.mimetype_params

            # Fix for Qt multipart/form-data boundaries
            # Qt boundaries start with "boundary_.oOo._" and are base64-encoded
            # https://github.com/qt/qtbase/blob/04b7fc2de3c97174a725bbd4fdc0f6e496c85861/src/network/access/qhttpmultipart.cpp#L400
            # Werkzeug header parser does not understand base64 chars "/+="
            if data.startswith(b'--boundary_.oOo._'):
                boundary = data[2 : data.find(b'\r\n')].decode('ascii')
                opts['boundary'] = boundary

            parser = werkzeug.formparser.FormDataParser(silent=False)
            _, form, files = parser.parse(
                stream,
                mimetype=self.contentTypeHeader,
                content_length=len(data),
                options=opts,
            )
            return list(form.items()) + list(files.items())
        except Exception as exc:
            raise error.BadRequest(f'form decode error: {exc}') from exc

    def env(self, key, default=''):
        return self._wz.environ.get(key, default)

    def has_param(self, key):
        self._parse()
        return key.lower() in self._parsed_params_lc

    def param(self, key, default=''):
        self._parse()
        return self._parsed_params_lc.get(key.lower(), default)

    def header(self, key, default=''):
        return self._wz.headers.get(key, default)

    def cookie(self, key, default=''):
        return self._wz.cookies.get(key, default)

    def content_responder(self, response):
        args: dict = {
            'mimetype': response.mimeType,
            'status': response.status or 200,
            'headers': {},
            'direct_passthrough': False,
        }

        if response.contentFilename:
            if response.contentFilename.isascii():
                args['headers']['Content-Disposition'] = f'attachment; filename="{response.contentFilename}"'
            else:
                args['headers']['Content-Disposition'] = 'attachment; filename="{}"; filename*=UTF-8\'\'{}'.format(
                    response.contentFilename.encode('ascii', errors='replace').decode('ascii'),
                    urllib.parse.quote(response.contentFilename, safe=''),
                )
            args['mimetype'] = args['mimetype'] or gws.lib.mime.for_path(response.contentFilename)

        if response.contentPath:
            args['response'] = werkzeug.wsgi.wrap_file(self.environ, open(response.contentPath, 'rb'))
            args['headers']['Content-Length'] = str(os.path.getsize(response.contentPath))
            args['mimetype'] = args['mimetype'] or gws.lib.mime.for_path(response.contentPath)
            args['direct_passthrough'] = True
        else:
            args['response'] = response.content

        if response.headers:
            args['headers'].update(response.headers)

        return Responder(**args)

    def redirect_responder(self, response):
        wz = werkzeug.utils.redirect(response.location, response.status or 302)
        if response.headers:
            wz.headers.update(response.headers)
        return Responder(wz=wz)

    def api_responder(self, response):
        typ = self.structOutput or self._STRUCT_JSON
        return Responder(
            response=self._encode_struct(response, typ),
            mimetype=self._struct_mime[typ],
            status=response.status or 200,
        )

    def error_responder(self, exc):
        err = exc if isinstance(exc, error.HTTPException) else error.InternalServerError()
        return Responder(wz=err.get_response(self._wz.environ))

    ##

    def absolute_url_for(self, path, **params):
        return self.site.url_for(self, path, 'absolute', **params)

    def relative_url_for(self, path, **params):
        return self.site.url_for(self, path, 'relative', **params)

    def canonical_url_for(self, path, **params):
        return self.site.url_for(self, path, 'canonical', **params)

    ##

    def set_session(self, sess):
        self.session = sess
        self.user = sess.user

    ##

    _CMD_PARAM_NAME = 'cmd'

    def _parse(self):
        """Parse the request once, on the first access to the parsed data."""
        if not self._parsed:
            self._parsed = True
            self._parse2()

    def _parse2(self):
        """Parse the origin, the command, the parameters and the structured payload."""
        self._parse_origin()

        path = self._wz.path
        args = dict(self._wz.args)

        w = self._apply_rewrite_rules(path)
        if w:
            path, qs = w
            args = {k: v[0] for k, v in gws.lib.net.parse_qs(qs, keep_blank_values=True).items()}

        # the server only understands requests to /_ or /_/commandName
        # GET params can be given as query string or encoded in the path
        # like _/commandName/param1/value1/param2/value2 etc

        path_parts = None

        if path == gws.c.SERVER_ENDPOINT:
            # example.com/_
            # the cmd param is expected to be in the query string or json
            cmd = ''
        elif path.startswith(gws.c.SERVER_ENDPOINT + '/'):
            # example.com/_/someCommand
            # the cmd param is in the url
            path_parts = path.split('/')
            cmd = path_parts[2]
            path_parts = path_parts[3:]
            self._parsed_path = '/'.join(path_parts)
        else:
            raise error.NotFound(f'invalid request path: {path!r}')

        if self.structInput:
            self._parsed_struct = self._decode_struct(self.structInput)
            self._parsed_command = cmd or self._parsed_struct.pop(self._CMD_PARAM_NAME, '')
        else:
            d = dict(args)
            if path_parts:
                for n in range(1, len(path_parts), 2):
                    d[path_parts[n - 1]] = path_parts[n]
            self._parsed_command = cmd or d.pop(self._CMD_PARAM_NAME, '')
            self._parsed_params = d
            self._parsed_params_lc = {k.lower(): v for k, v in d.items()}
            self._parsed_query_params = dict(args)

    def _apply_rewrite_rules(self, path):
        """Rewrite the request path with the first matching rule of the site.

        The rule target replaces the whole path, with ``$1``, ``$2`` etc. replaced by
        the pattern groups. As in nginx, a query string in the target comes before the
        request query string, and a target ending with ``?`` drops the request query string.

        Args:
            path: Request path.

        Returns:
            The rewritten path and query string, or ``None`` if no rule matches.

        Raises:
            ``error.Found``: If the target is an absolute URL or the rule has ``redirect`` set.
        """

        def find_rule():
            for rule in self.site.rewriteRules:
                if rule.reversed:
                    continue
                m = re.search(rule.pattern, path)
                if m:
                    return rule, m

        w = find_rule()
        if not w:
            return

        rule, m = w

        def group_value(ref):
            n = int(ref.group(1))
            return groups[n] if n < len(groups) else ''

        groups = [m.group(0)] + [g or '' for g in m.groups()]
        target = re.sub(r'\$(\d)', group_value, rule.target)

        target_path, sep, target_qs = target.partition('?')
        qs = self.environ.get('QUERY_STRING', '')

        if target_qs:
            target_qs = target_qs + ('&' + qs if qs else '')
        else:
            target_qs = '' if sep else qs

        if rule.redirect or gws.lib.net.is_abs_url(target_path):
            url = target_path + ('?' + target_qs if target_qs else '')
            raise error.Found(url)

        return target_path, target_qs

    def _parse_origin(self):
        """Determine the scheme, host, port and client address, and check the host.

        If the site has proxies, the values are taken from the ``X-Forwarded-*``
        headers. Requests for a host not in the site host names are rejected.
        """
        scheme = 'https' if self.site.ssl or self._wz.is_secure else 'http'
        host = self.environ.get('HTTP_HOST', '')
        ip = self.environ.get('REMOTE_ADDR', '')
        fwd_port = ''

        if self.site.proxyCount > 0:
            fwd = self._parse_proxy_headers()
            if fwd['host']:
                host = fwd['host']
            if fwd['port']:
                fwd_port = fwd['port']
            if fwd['scheme'] and not self.site.ssl:
                scheme = fwd['scheme']
            if fwd['ip']:
                ip = fwd['ip']

        host, _, port = host.strip().lower().partition(':')
        port = fwd_port or port

        try:
            port = int(port)
        except ValueError:
            port = 0

        if self.site.hostnames and host not in self.site.hostnames:
            raise error.BadRequest(f'invalid host {host!r}')

        self.scheme = scheme
        self.isSecure = scheme == 'https'
        self.host = host
        self.port = port
        self.ip = ip

    def _parse_proxy_headers(self):
        """Read the client's scheme, host, port and address from the ``X-Forwarded-*`` headers."""
        # read the client's scheme, host, port and address from the X-Forwarded headers
        # each value is returned as given, or as None if it cannot be trusted or is absent,
        # the caller is expected to provide the fallbacks
        #
        # X-Forwarded-For is a list to which every proxy appends the address it sees,
        # so with 'proxyCount' proxies in front of us, the client is the 'proxyCount'-th
        # element from the right. everything to the left of it originates from the client
        # and is not trustworthy, therefore a list which is too short yields no address at all
        #
        # X-Forwarded-Host, -Port and -Proto are normally set, not appended, by the outermost
        # proxy, and their lists are therefore shorter than the number of proxies.
        # for these, the leftmost element is used
        #
        # @TODO 'proxyCount' counts the proxies, it does not identify them. a request which
        # arrives over a shorter path, e.g. a monitoring client which bypasses the proxies,
        # is resolved against the wrong element. verifying the peer requires a list of
        # trusted proxy addresses

        d: dict = {'scheme': None, 'host': None, 'port': None, 'ip': None}

        p = self.environ.get('HTTP_X_FORWARDED_HOST', '').split(',')[0].strip()
        if p:
            d['host'] = p

        p = self.environ.get('HTTP_X_FORWARDED_PORT', '').split(',')[0].strip()
        if p:
            d['port'] = p

        p = self.environ.get('HTTP_X_FORWARDED_PROTO', '').split(',')[0].strip().lower()
        if p in ('http', 'https'):
            d['scheme'] = p

        lst = [s.strip() for s in self.environ.get('HTTP_X_FORWARDED_FOR', '').split(',')]
        if len(lst) >= self.site.proxyCount:
            p = lst[-self.site.proxyCount]
            if p:
                d['ip'] = p

        return d

    def _struct_type(self, header):
        """Return the structured data type (json or msgpack) for a content type header."""
        if header:
            header = header.lower()
            if header.startswith(self._struct_mime[self._STRUCT_JSON]):
                return self._STRUCT_JSON
            if header.startswith(self._struct_mime[self._STRUCT_MSGPACK]):
                return self._STRUCT_MSGPACK

    def _encode_struct(self, data, typ):
        """Encode data as JSON or MessagePack."""
        if typ == self._STRUCT_JSON:
            return gws.lib.jsonx.to_string(data)
        if typ == self._STRUCT_MSGPACK:
            return umsgpack.dumps(data, default=gws.u.to_dict)
        raise ValueError(f'invalid struct type {typ!r}')

    def _decode_struct(self, typ):
        """Decode the POST data as JSON or MessagePack."""
        if typ == self._STRUCT_JSON:
            try:
                data = gws.u.require(self.data())
                s = data.decode(encoding='utf-8', errors='strict')
                return gws.lib.jsonx.from_string(s)
            except Exception as exc:
                raise error.BadRequest('malformed json request') from exc

        if typ == self._STRUCT_MSGPACK:
            try:
                data = gws.u.require(self.data())
                return umsgpack.loads(data)
            except Exception as exc:
                raise error.BadRequest('malformed msgpack request') from exc

        raise ValueError(f'invalid struct type {typ!r}')
