import werkzeug.test

import gws
import gws.base.web.wsgi
import gws.base.web.wsgi_app
import gws.test.util as u


def _root(site_cfg=''):
    cfg = f'''
        web.sites+ {{
            host "*"
            {site_cfg}
        }}
    '''
    return u.gws_root(cfg)


def _request(root, **environ):
    req = gws.base.web.wsgi.Requester(
        root,
        {'REQUEST_METHOD': 'GET', 'PATH_INFO': gws.c.SERVER_ENDPOINT, **environ},
        root.app.webMgr.site,
    )
    req.parse()
    return req


##


def test_ip_is_the_remote_address():
    root = _root()
    req = _request(root, REMOTE_ADDR='1.1.1.1')
    assert req.ip == '1.1.1.1'


def test_forwarded_headers_are_ignored_without_proxy_count():
    root = _root()
    req = _request(
        root,
        REMOTE_ADDR='1.1.1.1',
        HTTP_X_FORWARDED_FOR='9.9.9.9',
        HTTP_X_FORWARDED_PROTO='https',
        HTTP_X_FORWARDED_HOST='example.com',
        HTTP_X_FORWARDED_PORT='8080',
    )
    assert req.ip == '1.1.1.1'
    assert req.scheme == 'http'
    assert req.isSecure is False
    assert req.host == ''
    assert req.port == 0


def test_one_proxy_uses_the_last_forwarded_address():
    root = _root('proxyCount 1')
    req = _request(root, REMOTE_ADDR='1.1.1.1', HTTP_X_FORWARDED_FOR='9.9.9.9, 2.2.2.2')
    assert req.ip == '2.2.2.2'


def test_two_proxies_use_the_second_forwarded_address_from_the_right():
    root = _root('proxyCount 2')
    req = _request(root, REMOTE_ADDR='1.1.1.1', HTTP_X_FORWARDED_FOR='9.9.9.9, 2.2.2.2, 3.3.3.3')
    assert req.ip == '2.2.2.2'


def test_a_short_forwarded_list_falls_back_to_the_remote_address():
    root = _root('proxyCount 3')
    req = _request(root, REMOTE_ADDR='1.1.1.1', HTTP_X_FORWARDED_FOR='9.9.9.9, 2.2.2.2')
    assert req.ip == '1.1.1.1'


def test_a_missing_forwarded_header_falls_back_to_the_remote_address():
    root = _root('proxyCount 1')
    req = _request(root, REMOTE_ADDR='1.1.1.1')
    assert req.ip == '1.1.1.1'


def test_forwarded_host_proto_and_port_are_used_with_proxy_count():
    root = _root('proxyCount 1')
    req = _request(
        root,
        REMOTE_ADDR='1.1.1.1',
        HTTP_HOST='internal.example.com',
        HTTP_X_FORWARDED_HOST='example.com',
        HTTP_X_FORWARDED_PROTO='https',
        HTTP_X_FORWARDED_PORT='8080',
    )
    assert req.host == 'example.com'
    assert req.scheme == 'https'
    assert req.isSecure is True
    assert req.port == 8080


def test_the_forwarded_port_wins_over_the_host_header_port():
    root = _root('proxyCount 1')
    req = _request(
        root,
        HTTP_HOST='internal.example.com:3333',
        HTTP_X_FORWARDED_PORT='8080',
    )
    assert req.port == 8080


def test_the_host_header_port_is_used_without_a_forwarded_port():
    root = _root('proxyCount 1')
    req = _request(root, HTTP_HOST='example.com:1234')
    assert req.port == 1234


def test_an_invalid_forwarded_proto_is_ignored():
    root = _root('proxyCount 1')
    req = _request(root, HTTP_X_FORWARDED_PROTO='ftp')
    assert req.scheme == 'http'


def test_hostnames_are_matched_against_the_forwarded_host():
    root = _root('proxyCount 1 hostnames [ "example.com" ]')

    req = _request(root, HTTP_HOST='internal.example.com', HTTP_X_FORWARDED_HOST='example.com')
    assert req.host == 'example.com'

    with u.raises(gws.base.web.error.BadRequest):
        _request(root, HTTP_HOST='example.com', HTTP_X_FORWARDED_HOST='evil.example.com')


def _rewrite_root(rules):
    return _root(f'withDefaultRewriteRules false rewriteRules [ {rules} ]')


def test_a_path_without_a_matching_rule_is_not_found():
    root = _rewrite_root('{ pattern "^/path_1$" target "/_/command_1" }')
    with u.raises(gws.base.web.error.NotFound):
        _request(root, PATH_INFO='/path_2')


def test_a_rule_target_replaces_the_whole_path():
    root = _rewrite_root('{ pattern "^/path_1" target "/_/command_1" }')
    req = _request(root, PATH_INFO='/path_1/extra_1')
    assert req.command() == 'command_1'
    assert req.path() == ''


def test_the_first_matching_rule_wins():
    root = _rewrite_root('''
        { pattern "^/path_1" target "/_/command_1" }
        { pattern "^/path_1" target "/_/command_2" }
    ''')
    req = _request(root, PATH_INFO='/path_1')
    assert req.command() == 'command_1'


def test_reversed_rules_are_not_applied_to_requests():
    root = _rewrite_root('{ pattern "^/path_1$" target "/_/command_1" reversed true }')
    with u.raises(gws.base.web.error.NotFound):
        _request(root, PATH_INFO='/path_1')


def test_groups_are_substituted_into_the_target():
    root = _rewrite_root('{ pattern "^/path_1/([a-z0-9_]+)/([a-z0-9_]+)$" target "/_/command_1/name_1/$2/name_2/$1" }')
    req = _request(root, PATH_INFO='/path_1/value_1/value_2')
    assert req.command() == 'command_1'
    assert req.params() == {'name_1': 'value_2', 'name_2': 'value_1'}


def test_unmatched_and_missing_groups_are_empty():
    root = _rewrite_root('{ pattern "^/path_1(/x)?$" target "/_/command_1/name_1/a$1$5b" }')
    req = _request(root, PATH_INFO='/path_1')
    assert req.params() == {'name_1': 'ab'}


def test_the_request_query_string_is_kept():
    root = _rewrite_root('{ pattern "^/path_1$" target "/_/command_1" }')
    req = _request(root, PATH_INFO='/path_1', QUERY_STRING='name_1=value_1')
    assert req.params() == {'name_1': 'value_1'}
    assert req.query_params() == {'name_1': 'value_1'}


def test_blank_values_are_kept_after_a_rewrite():
    root = _rewrite_root('{ pattern "^/path_1$" target "/_/command_1" }')
    req = _request(root, PATH_INFO='/path_1', QUERY_STRING='name_1=&name_2=value_2')
    assert req.params() == {'name_1': '', 'name_2': 'value_2'}


def test_query_params_do_not_include_path_params():
    root = _root()
    req = _request(root, PATH_INFO='/_/command_1/name_1/value_1', QUERY_STRING='name_2=value_2')
    assert req.params() == {'name_1': 'value_1', 'name_2': 'value_2'}
    assert req.query_params() == {'name_2': 'value_2'}


def test_the_target_query_string_comes_first():
    root = _rewrite_root('{ pattern "^/path_1$" target "/_/command_1?name_1=value_1&name_2=value_2" }')
    req = _request(root, PATH_INFO='/path_1', QUERY_STRING='name_1=value_3&name_3=value_4')
    assert req.params() == {'name_1': 'value_1', 'name_2': 'value_2', 'name_3': 'value_4'}


def test_a_trailing_question_mark_drops_the_request_query_string():
    root = _rewrite_root('{ pattern "^/path_1$" target "/_/command_1?" }')
    req = _request(root, PATH_INFO='/path_1', QUERY_STRING='name_1=value_1')
    assert req.params() == {}


def test_an_absolute_target_redirects():
    root = _rewrite_root('{ pattern "^/path_1/(.*)$" target "https://example.com/$1" }')
    with u.raises(gws.base.web.error.Found) as exc:
        _request(root, PATH_INFO='/path_1/path_2', QUERY_STRING='name_1=value_1')
    assert exc.value.location == 'https://example.com/path_2?name_1=value_1'


def test_a_redirect_rule_redirects_to_a_relative_target():
    root = _rewrite_root('{ pattern "^/path_1/(.*)$" target "/path_2/$1.html" redirect true }')
    with u.raises(gws.base.web.error.Found) as exc:
        _request(root, PATH_INFO='/path_1/file_1', QUERY_STRING='name_1=value_1')
    assert exc.value.location == '/path_2/file_1.html?name_1=value_1'


def test_a_redirect_rule_without_query_string():
    root = _rewrite_root('{ pattern "^/$" target "/index.html" redirect true }')
    with u.raises(gws.base.web.error.Found) as exc:
        _request(root, PATH_INFO='/')
    assert exc.value.location == '/index.html'


def test_redirect_is_ignored_for_reversed_rules():
    root = _rewrite_root('{ pattern "^/path_1$" target "/_/command_1" reversed true redirect true }')
    with u.raises(gws.base.web.error.NotFound):
        _request(root, PATH_INFO='/path_1')


def test_a_redirect_response_has_the_location_header():
    root = _rewrite_root('{ pattern "^/$" target "/index.html" redirect true }')
    res = _app_response(root, '/')
    assert res.status_code == 302
    assert res.headers['Location'] == '/index.html'


def test_default_rules_map_the_home_and_project_pages():
    root = _root()

    req = _request(root, PATH_INFO='/')
    assert req.command() == 'webPage'
    assert req.params() == {'name': 'home'}

    req = _request(root, PATH_INFO='/project/project_1')
    assert req.command() == 'webPage'
    assert req.params() == {'name': 'project', 'projectUid': 'project_1'}


def _app_response(root, path, method='GET'):
    client = werkzeug.test.Client(gws.base.web.wsgi_app.make_application(root))
    return client.open(path, method=method)


def test_security_headers_are_added_to_app_responses():
    root = _root('contentSecurityPolicy "csp_1" permissionsPolicy "pp_1" xFrameOptions "SAMEORIGIN"')
    for res in [
        _app_response(root, '/_/command_1'),
        _app_response(root, '/path_1'),
        _app_response(root, '/_', method='OPTIONS'),
    ]:
        assert res.headers['Content-Security-Policy'] == 'csp_1'
        assert res.headers['Permissions-Policy'] == 'pp_1'
        assert res.headers['X-Frame-Options'] == 'SAMEORIGIN'
        assert res.headers['Referrer-Policy'] == 'strict-origin-when-cross-origin'
        assert res.headers['X-Content-Type-Options'] == 'nosniff'
        assert 'Access-Control-Allow-Origin' not in res.headers


def test_empty_security_options_are_not_sent():
    root = _root('contentSecurityPolicy "" permissionsPolicy "" xFrameOptions ""')
    res = _app_response(root, '/_/command_1')
    assert 'Content-Security-Policy' not in res.headers
    assert 'Permissions-Policy' not in res.headers
    assert 'X-Frame-Options' not in res.headers
    assert res.headers['X-Content-Type-Options'] == 'nosniff'


def test_cors_headers_come_from_the_config():
    root = _root('cors { allowOrigin "https://example.com" allowCredentials true allowHeaders "header_1" maxAge 10 }')
    res = _app_response(root, '/_', method='OPTIONS')
    assert res.headers['Access-Control-Allow-Origin'] == 'https://example.com'
    assert res.headers['Access-Control-Allow-Credentials'] == 'true'
    assert res.headers['Access-Control-Allow-Headers'] == 'header_1'
    assert res.headers['Access-Control-Allow-Methods'] == 'POST, OPTIONS'
    assert res.headers['Access-Control-Max-Age'] == '10'


def test_headers_set_by_the_response_are_kept(monkeypatch):
    root = _root('xFrameOptions "SAMEORIGIN"')

    def handle(root, req):
        res = gws.base.web.wsgi.Responder(response='', status=200)
        res.add_header('X-Frame-Options', 'DENY')
        return res

    monkeypatch.setattr(gws.base.web.wsgi_app, 'handle_request_2', handle)
    res = _app_response(root, '/_/command_1')
    assert res.headers.getlist('X-Frame-Options') == ['DENY']
    assert res.headers['X-Content-Type-Options'] == 'nosniff'
