import gws
import gws.test.util as u
import gws.lib.xmlx
import gws.lib.xmlx.validator


OUTPUT_SCHEMA_CSW = 'http://www.opengis.net/cat/csw/2.0.2'
OUTPUT_SCHEMA_GMD = 'http://www.isotc211.org/2005/gmd'


@u.fixture(scope='module')
def root():
    cfg = """
        permissions.all "allow all"

        actions [
            { type "ows" }
        ]
        
        owsServices+ {
            type "csw"
            uid "CSW_1"
            withInspireMeta true
            metadata {DEFAULT_METADATA}
        }

        helpers+ {
            type "xml"
            namespaces+ {
                xmlns "demo"
                uri "http://localhost/_/owsXml/namespace/demo"
            }
        }

        projects+ {
            uid "PROJECT_1"
            metadata.abstract "ABSTRACT"
            metadata.keywords ["aaa" "bbb"]
            map.extent [0 0 100 200]
            map.srs "EPSG:3857"
            map.layers+ {
                uid "LAYER_1"
                title "LAYER_1"
                type "geojson"
                provider.path "/gws-app/gws/plugin/ows_server/wfs/_test/1.geojson"
                ows.xmlns "demo"
                withSearch true
            }
        }
    """

    yield u.gws_root(cfg, DEFAULT_METADATA=u.metadata.DEFAULT)


def test_valid_GetCapabilities(root: gws.Root):
    s = u.http.get(
        root,
        '/_/owsService',
        query_string={
            'request': 'GetCapabilities',
            'serviceUid': 'CSW_1',
        },
    )
    gws.u.write_file_b(f'{gws.c.VAR_DIR}/csw_GetCapabilities.xml', s.get_data())
    assert gws.lib.xmlx.validator.validate(s.get_data())


def test_valid_GetRecords(root: gws.Root):
    s = u.http.get(
        root,
        '/_/owsService',
        query_string={
            'request': 'GetRecords',
            'serviceUid': 'CSW_1',
        },
    )
    gws.u.write_file_b(f'{gws.c.VAR_DIR}/csw_GetRecords.xml', s.get_data())
    assert gws.lib.xmlx.validator.validate(s.get_data())


@u.fixture(scope='module')
def root_with_record():
    cfg = """
        permissions.all "allow all"

        actions [
            { type "ows" }
        ]

        owsServices+ {
            type "csw"
            uid "CSW_1"
            metadata {DEFAULT_METADATA}
        }

        projects+ {
            uid "PROJECT_1"
            metadata.catalogUid "project_1"
            map.extent [0 0 100 200]
            map.srs "EPSG:3857"
            map.layers+ {
                uid "LAYER_1"
                title "LAYER_1"
                type "geojson"
                provider.path "/gws-app/gws/plugin/ows_server/wfs/_test/1.geojson"
            }
        }
    """

    yield u.gws_root(cfg, DEFAULT_METADATA=u.metadata.DEFAULT)


def test_GetRecordById(root_with_record: gws.Root):
    s = u.http.get(
        root_with_record,
        '/_/owsService',
        query_string={
            'request': 'GetRecordById',
            'serviceUid': 'CSW_1',
            'id': 'project_1',
            'outputSchema': OUTPUT_SCHEMA_GMD,
        },
    )
    xml = s.get_data()
    el = gws.lib.xmlx.from_string(xml, gws.XmlOptions(removeNamespaces=True))
    assert el.name == 'GetRecordByIdResponse'
    md_list = el.findall('MD_Metadata')
    assert len(md_list) == 1
    assert md_list[0].find('language') is not None


def test_GetRecordById_unknown_id(root_with_record: gws.Root):
    s = u.http.get(
        root_with_record,
        '/_/owsService',
        query_string={
            'request': 'GetRecordById',
            'serviceUid': 'CSW_1',
            'id': 'unknown_1',
        },
    )
    xml = s.get_data()
    el = gws.lib.xmlx.from_string(xml, gws.XmlOptions(removeNamespaces=True))
    assert el.name == 'GetRecordByIdResponse'
    assert el.children() == []


def test_GetRecords_output_schema_default(root_with_record: gws.Root):
    s = u.http.get(
        root_with_record,
        '/_/owsService',
        query_string={
            'request': 'GetRecords',
            'serviceUid': 'CSW_1',
        },
    )
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    assert el.find('SearchResults').get('recordSchema') == OUTPUT_SCHEMA_CSW
    uids = [r.textof('identifier') for r in el.findall('SearchResults/Record')]
    assert sorted(uids) == ['cataloguid1', 'project_1']


def test_GetRecords_output_schema_gmd(root_with_record: gws.Root):
    s = u.http.get(
        root_with_record,
        '/_/owsService',
        query_string={
            'request': 'GetRecords',
            'serviceUid': 'CSW_1',
            'outputSchema': OUTPUT_SCHEMA_GMD,
        },
    )
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    assert el.find('SearchResults').get('recordSchema') == OUTPUT_SCHEMA_GMD
    uids = [r.textof('fileIdentifier/CharacterString') for r in el.findall('SearchResults/MD_Metadata')]
    assert sorted(uids) == ['cataloguid1', 'project_1']


def test_GetRecords_output_schema_csw(root_with_record: gws.Root):
    s = u.http.get(
        root_with_record,
        '/_/owsService',
        query_string={
            'request': 'GetRecords',
            'serviceUid': 'CSW_1',
            'outputSchema': OUTPUT_SCHEMA_CSW,
        },
    )
    assert gws.lib.xmlx.validator.validate(s.get_data())
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    assert el.find('SearchResults').get('recordSchema') == OUTPUT_SCHEMA_CSW
    assert el.findall('SearchResults/MD_Metadata') == []
    uids = [r.textof('identifier') for r in el.findall('SearchResults/Record')]
    assert sorted(uids) == ['cataloguid1', 'project_1']


def test_GetRecords_output_schema_csw_post(root_with_record: gws.Root):
    s = u.http.post(
        root_with_record,
        '/_/owsService/serviceUid/CSW_1',
        data=f'<GetRecords xmlns="{OUTPUT_SCHEMA_CSW}" outputSchema="{OUTPUT_SCHEMA_CSW}"/>',
        content_type='application/xml',
    )
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    assert len(el.findall('SearchResults/Record')) == 2


def test_GetRecords_output_schema_invalid(root_with_record: gws.Root):
    s = u.http.get(
        root_with_record,
        '/_/owsService',
        query_string={
            'request': 'GetRecords',
            'serviceUid': 'CSW_1',
            'outputSchema': 'schema_1',
        },
    )
    assert s.status_code == 400
    assert 'InvalidParameterValue' in s.text


def test_GetRecordById_output_schema_csw(root_with_record: gws.Root):
    s = u.http.get(
        root_with_record,
        '/_/owsService',
        query_string={
            'request': 'GetRecordById',
            'serviceUid': 'CSW_1',
            'id': 'project_1',
            'outputSchema': OUTPUT_SCHEMA_CSW,
        },
    )
    assert gws.lib.xmlx.validator.validate(s.get_data())
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    assert el.findall('MD_Metadata') == []
    records = el.findall('Record')
    assert len(records) == 1
    assert records[0].textof('identifier') == 'project_1'


def test_GetRecordById_output_schema_csw_bounding_box(root_with_record: gws.Root, monkeypatch):
    service = root_with_record.get('CSW_1')
    monkeypatch.setattr(service.mdMap['project_1'], 'wgsExtent', [7, 51, 8, 52])
    s = u.http.get(
        root_with_record,
        '/_/owsService',
        query_string={
            'request': 'GetRecordById',
            'serviceUid': 'CSW_1',
            'id': 'project_1',
            'outputSchema': OUTPUT_SCHEMA_CSW,
        },
    )
    assert gws.lib.xmlx.validator.validate(s.get_data())
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    assert el.textof('Record/BoundingBox/LowerCorner') == '51.0000000 7.0000000'
    assert el.textof('Record/BoundingBox/UpperCorner') == '52.0000000 8.0000000'


def test_GetRecordById_link(root_with_record: gws.Root):
    link = root_with_record.get('CSW_1').mdMap['project_1'].metaLinks[-1]
    assert link.type == 'TC211'
    s = u.http.get(root_with_record, link.url)
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    assert el.textof('MD_Metadata/fileIdentifier/CharacterString') == 'project_1'


def test_DescribeRecord(root: gws.Root):
    s = u.http.get(root, '/_/owsService', query_string={'request': 'DescribeRecord', 'serviceUid': 'CSW_1'})
    assert gws.lib.xmlx.validator.validate(s.get_data())
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    assert el.name == 'DescribeRecordResponse'
    schemas = {}
    for e in el.findall('SchemaComponent'):
        assert e.find('schema').get('targetNamespace') == e.get('targetNamespace')
        schemas[e.get('targetNamespace')] = e.find('schema/include').get('schemaLocation')
    assert schemas == {
        OUTPUT_SCHEMA_CSW: 'http://schemas.opengis.net/csw/2.0.2/record.xsd',
        OUTPUT_SCHEMA_GMD: 'http://schemas.opengis.net/iso/19139/20070417/gmd/gmd.xsd',
    }


def test_GetCapabilities_operations(root: gws.Root):
    s = u.http.get(root, '/_/owsService', query_string={'request': 'GetCapabilities', 'serviceUid': 'CSW_1'})
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    ops = {e.get('name'): e for e in el.findall('OperationsMetadata/Operation')}
    assert set(ops) == {'GetCapabilities', 'DescribeRecord', 'GetRecords', 'GetRecordById'}
    for name in ['GetRecords', 'GetRecordById']:
        params = {e.get('name'): e.textlist('Value') for e in ops[name].findall('Parameter')}
        assert params['outputSchema'] == [OUTPUT_SCHEMA_CSW, OUTPUT_SCHEMA_GMD]


def _custom_prefixes(root, query):
    s = u.http.get(
        root,
        '/_/owsService',
        query_string={
            'request': 'GetRecords',
            'serviceUid': 'CSW_1',
            'outputSchema': OUTPUT_SCHEMA_GMD,
            **query,
        },
    )
    el = gws.lib.xmlx.from_string(s.get_data())
    return {ns.prefix: ns.uri for ns in el.namespaces}


def test_namespace_param(root_with_record: gws.Root):
    ns = _custom_prefixes(root_with_record, {'namespace': f'xmlns(x_1={OUTPUT_SCHEMA_GMD}),xmlns(x_2={OUTPUT_SCHEMA_CSW})'})
    assert ns['x_1'] == OUTPUT_SCHEMA_GMD
    assert ns['x_2'] == OUTPUT_SCHEMA_CSW
    assert 'gmd' not in ns
    assert 'csw' not in ns


def test_namespaces_param(root_with_record: gws.Root):
    ns = _custom_prefixes(root_with_record, {'namespaces': f'xmlns(x_1,{OUTPUT_SCHEMA_GMD}), xmlns( x_2 , {OUTPUT_SCHEMA_CSW} )'})
    assert ns['x_1'] == OUTPUT_SCHEMA_GMD
    assert ns['x_2'] == OUTPUT_SCHEMA_CSW


def test_namespace_param_ignores_default_namespace(root_with_record: gws.Root):
    for default in [OUTPUT_SCHEMA_CSW, '=' + OUTPUT_SCHEMA_CSW]:
        ns = _custom_prefixes(root_with_record, {'namespace': f'xmlns({default}),xmlns(x_1={OUTPUT_SCHEMA_GMD})'})
        assert ns['x_1'] == OUTPUT_SCHEMA_GMD
        assert ns['csw'] == OUTPUT_SCHEMA_CSW
