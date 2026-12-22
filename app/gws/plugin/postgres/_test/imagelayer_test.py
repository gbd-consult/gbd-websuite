import gws
import gws.lib.image
import gws.test.util as u

SLD = '''<?xml version="1.0" encoding="UTF-8"?>
<StyledLayerDescriptor version="1.0.0" xmlns="http://www.opengis.net/sld" xmlns:ogc="http://www.opengis.net/ogc">
    <NamedLayer>
        <Name>layer_1</Name>
        <UserStyle>
            <FeatureTypeStyle>
                <Rule>
                    <Name>rule_1</Name>
                    <ogc:Filter>
                        <ogc:PropertyIsEqualTo>
                            <ogc:PropertyName>kind</ogc:PropertyName>
                            <ogc:Literal>a</ogc:Literal>
                        </ogc:PropertyIsEqualTo>
                    </ogc:Filter>
                    <PolygonSymbolizer>
                        <Fill><CssParameter name="fill">#ff0000</CssParameter></Fill>
                    </PolygonSymbolizer>
                </Rule>
                <Rule>
                    <Name>rule_2</Name>
                    <ogc:Filter>
                        <ogc:PropertyIsEqualTo>
                            <ogc:PropertyName>kind</ogc:PropertyName>
                            <ogc:Literal>b</ogc:Literal>
                        </ogc:PropertyIsEqualTo>
                    </ogc:Filter>
                    <PolygonSymbolizer>
                        <Fill><CssParameter name="fill">#00ff00</CssParameter></Fill>
                    </PolygonSymbolizer>
                </Rule>
            </FeatureTypeStyle>
        </UserStyle>
    </NamedLayer>
</StyledLayerDescriptor>
'''


@u.fixture(scope='module')
def root():
    u.pg.create('poly_1', {'id': 'int primary key', 'kind': 'text', 'geom': 'geometry(polygon,3857)'})
    u.pg.insert('poly_1', [
        dict(id=1, kind='a', geom=u.pg.ewkb('POLYGON((0 0, 100 0, 100 100, 0 100, 0 0))')),
        dict(id=2, kind='b', geom=u.pg.ewkb('POLYGON((200 0, 300 0, 300 100, 200 100, 200 0))')),
    ])

    sld_path = gws.c.EPHEMERAL_DIR + '/imagelayer_test.sld'
    gws.u.write_file(sld_path, SLD)

    cfg = f'''
        permissions.all "allow all"
        actions+ {{ type 'map' }}
        projects+ {{
            uid "A"
            map.crs 3857
            map.layers+ {{
                uid "DEFAULT"
                type "postgresimage"
                withSearch true
                withLegend true
                tableName "poly_1"
            }}
            map.layers+ {{
                uid "SLD"
                type "postgresimage"
                withSearch true
                withLegend true
                tableName "poly_1"
                sldPath "{sld_path}"
                sldName "layer_1"
            }}
            map.layers+ {{
                uid "KEY_SIZE"
                type "postgresimage"
                withLegend true
                tableName "poly_1"
                sldPath "{sld_path}"
                sldName "layer_1"
                legend {{
                    type "postgresimage"
                    options {{ keyWidth 60 keyHeight 40 }}
                }}
            }}
        }}
    '''
    yield u.gws_root(cfg)


def _box(root, layer_uid):
    res = u.http.get(root, f'/_/mapGetBox/layerUid/{layer_uid}/crs/EPSG:3857/bbox/0,0,300,100/width/300/height/100')
    assert res.status_code == 200
    return gws.lib.image.from_bytes(res.data).convert('RGBA').to_array()


def test_default_style(root: gws.Root):
    arr = _box(root, 'DEFAULT')
    r, g, b, a = arr[50, 50]
    assert (r, g) == (0, 0)
    assert b > 200
    assert 100 < a < 160
    assert arr[50, 150][3] == 0


def test_sld_style(root: gws.Root):
    arr = _box(root, 'SLD')
    assert tuple(arr[50, 50]) == (255, 0, 0, 255)
    assert tuple(arr[50, 250]) == (0, 255, 0, 255)
    assert arr[50, 150][3] == 0


def test_legend_has_one_entry_per_rule(root: gws.Root):
    layer = root.get('SLD', gws.ext.object.layer)
    lro = layer.legend.render()
    w, h = lro.size
    assert h >= 2 * 25


def test_legend_key_size_from_options(root: gws.Root):
    w1, h1 = root.get('SLD', gws.ext.object.layer).legend.render().size
    w2, h2 = root.get('KEY_SIZE', gws.ext.object.layer).legend.render().size
    assert w2 - w1 == 60 - 25
    assert h2 - h1 == 2 * (40 - 25)


def test_is_searchable_image_layer(root: gws.Root):
    layer = root.get('DEFAULT', gws.ext.object.layer)
    assert layer.canRenderBox
    assert not layer.canRenderSvg
    assert layer.isSearchable
