import time

import gws
import gws.lib.sa as sa
import gws.test.util as u
import gws.base.database.provider


@u.fixture(scope='module')
def db():
    u.pg.create_schema('s1')
    u.pg.create_schema('s2')
    u.pg.create('s1.tab1', {'id': 'int primary key', 'a': 'text'})
    u.pg.create('s2.tab2', {'id': 'int primary key', 'a': 'text'})

    root = u.gws_root()
    yield u.pg.provider(root)


##


def test_table(db):
    tab = db.table('s1.tab1')
    assert tab is not None
    with u.raises(sa.Error):
        tab = db.table('s1.ZZZ')


def test_count(db: gws.DatabaseProvider):
    tab = db.table('s1.tab1')

    with db.begin() as conn:
        conn.execute('truncate s1.tab1')
        conn.execute(
            tab.insert().values(
            [
                {'id': 1, 'a': 'X'},
                {'id': 2, 'a': 'Y'},
                {'id': 3, 'a': 'Z'},
            ]),
        )
        assert db.count(tab) == 3


def test_has_table(db):
    assert db.has_table('s1.tab1') is True
    assert db.has_table('s1.nonexistent') is False


def _provider_with_cache_life_time(life_time):
    cfg = f"""
        database.providers+ {{
            uid "PROVIDER_1"
            type "postgres"
            host     {u.option('service.postgres.host')!r}
            port     {int(u.option('service.postgres.port'))}
            username {u.option('service.postgres.user')!r}
            password {u.option('service.postgres.password')!r}
            database {u.option('service.postgres.database')!r}
            schemaCacheLifeTime {life_time}
        }}
    """
    root = u.gws_root(cfg)
    return root.get('PROVIDER_1')


def test_schema_cache_without_life_time_is_kept():
    u.pg.create_schema('s3')
    db = _provider_with_cache_life_time(0)

    assert db.has_table('s3.table_1') is False
    u.pg.create('s3.table_1', {'id': 'int primary key'})
    assert db.has_table('s3.table_1') is False


def test_schema_cache_expires_after_life_time():
    u.pg.create_schema('s4')
    db = _provider_with_cache_life_time(1)

    assert db.has_table('s4.table_1') is False
    u.pg.create('s4.table_1', {'id': 'int primary key'})
    assert db.has_table('s4.table_1') is False
    time.sleep(2.1)
    assert db.has_table('s4.table_1') is True


def test_has_schema(db):
    assert db.has_schema('s1') is True
    assert db.has_schema('s2') is True
    assert db.has_schema('no_such_schema') is False


def test_column(db):
    col = db.column('s1.tab1', 'a')
    assert col is not None
    with u.raises(sa.Error):
        db.column('s1.tab1', 'no_such_column')


def test_has_column(db):
    assert db.has_column('s1.tab1', 'id') is True
    assert db.has_column('s1.tab1', 'a') is True
    assert db.has_column('s1.tab1', 'missing') is False
