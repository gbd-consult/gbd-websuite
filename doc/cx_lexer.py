"""Pygments lexer for GWS configuration files (SLON with Jump template commands)."""

from pygments.lexer import RegexLexer, bygroups, include, using
from pygments.lexers.python import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, Punctuation, String, Text, Whitespace

_WORD = r'[^\s\[\]{}(),=:#/\'"`\\]+'
_END = r'(?=[\s\[\]{}(),=:#/]|$)'

_NUMBER = (
    r'[+-]?(?:0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+'
    r'|(?:\d[\d_]*(?:\.\d[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d+)?)' + _END
)

_CONSTANT = r'(?i:true|false|on|off|yes|no|null|none)' + _END

_ECHO = r'(\{)([^\s{}@](?:[^{}\n]|\{[^{}\n]*\})*)(\})'
_ECHO_TOKENS = bygroups(String.Interpol, using(PythonLexer), String.Interpol)


def _raw_block(names, token):
    return (
        r'^([ \t]*@(?:' + names + r'))((?:[ \t]+\w+)?)([ \t]*\n)([\s\S]*?)(^[ \t]*@end\2[ \t]*$)',
        bygroups(Comment.Preproc, Name.Label, Whitespace, token, Comment.Preproc),
    )


def _scalar(pop):
    def rule(regex, token, state=None):
        if pop:
            return regex, token, (('#pop', state) if state else '#pop')
        if state:
            return regex, token, state
        return regex, token

    return [
        rule(r'"""', String, 'tdq'),
        rule(r"'''", String, 'tsq'),
        rule(r'"', String, 'dq'),
        rule(r"'", String, 'sq'),
        rule(r'`', String, 'bt'),
        rule(_NUMBER, Number),
        rule(_CONSTANT, Keyword.Constant),
        rule(r'(' + _WORD + r')(\()', bygroups(Name.Function, Punctuation), 'call'),
        rule(_WORD, String),
    ]


class CxLexer(RegexLexer):
    name = 'GWS Config'
    aliases = ['cx']
    filenames = ['*.cx']

    tokens = {
        'jump': [
            _raw_block('comment|skip', Comment.Multiline),
            _raw_block('quote', String),
            _raw_block('code', using(PythonLexer)),
            (r'^[ \t]*@#.*$', Comment.Single),
            (r'^([ \t]*@\w+)(.*)$', bygroups(Comment.Preproc, using(PythonLexer))),
            (r'@@|\{\{|\}\}', String.Escape),
            (r'(\{@\w+)([^}\n]*)(\})', bygroups(Comment.Preproc, using(PythonLexer), Comment.Preproc)),
            (_ECHO, _ECHO_TOKENS),
        ],
        'space': [
            (r'\n', Whitespace),
            (r'[ \t\r\f]+', Whitespace),
            (r'(#|//).*$', Comment.Single),
            (r'/\*[\s\S]*?\*/', Comment.Multiline),
        ],
        'root': [
            include('object'),
        ],
        'object': [
            (_ECHO, _ECHO_TOKENS, 'value'),
            include('jump'),
            include('space'),
            (r'\}', Punctuation, '#pop'),
            (r',', Punctuation),
            (r'\{', Punctuation, 'object'),
            (r'\[', Punctuation, 'array'),
            (r'"(?:\\.|[^"\\\n])*"', Name.Attribute, 'value'),
            (r"'[^'\n]*'", Name.Attribute, 'value'),
            (_NUMBER, Number, 'value'),
            (_WORD, Name.Attribute, 'value'),
            (r'.', Text),
        ],
        'value': [
            (_ECHO, _ECHO_TOKENS, '#pop'),
            include('jump'),
            (r'\n', Whitespace, '#pop'),
            include('space'),
            (r'[:=]', Operator),
            (r'\{', Punctuation, ('#pop', 'object')),
            (r'\[', Punctuation, ('#pop', 'array')),
            *_scalar(pop=True),
            (r'[\]}]', Punctuation, '#pop:2'),
            (r'.', Text, '#pop'),
        ],
        'array': [
            include('jump'),
            include('space'),
            (r'\]', Punctuation, '#pop'),
            (r',', Punctuation),
            (r'\{', Punctuation, 'object'),
            (r'\[', Punctuation, 'array'),
            *_scalar(pop=False),
            (r'.', Text),
        ],
        'call': [
            include('jump'),
            include('space'),
            (r'\)', Punctuation, '#pop'),
            (r'\{', Punctuation, 'object'),
            (r'\[', Punctuation, 'array'),
            *_scalar(pop=False),
            (r'.', Text),
        ],
        'escape': [
            (r'\\(?:u\{[0-9a-fA-F]+\}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|x[0-9a-fA-F]{2}|.)', String.Escape),
        ],
        'dq': [
            include('jump'),
            include('escape'),
            (r'"', String, '#pop'),
            (r'[^"\\{}@\n]+', String),
            (r'.', String),
        ],
        'sq': [
            include('jump'),
            (r"'", String, '#pop'),
            (r"[^'{}@\n]+", String),
            (r'.', String),
        ],
        'tdq': [
            include('jump'),
            include('escape'),
            (r'"""', String, '#pop'),
            (r'[^"\\{}@\n]+', String),
            (r'[\s\S]', String),
        ],
        'tsq': [
            include('jump'),
            (r"'''", String, '#pop'),
            (r"[^'{}@\n]+", String),
            (r'[\s\S]', String),
        ],
        'bt': [
            include('jump'),
            include('escape'),
            (r'`', String, '#pop'),
            (r'[^`\\{}@\n]+', String),
            (r'[\s\S]', String),
        ],
    }
