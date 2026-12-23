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
            maxFeatureCount 10000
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
            maxFeatureCount 10000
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
            'elementSetName': 'full',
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
            'resultType': 'results',
            'elementSetName': 'full',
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
            'resultType': 'results',
            'elementSetName': 'full',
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
            'resultType': 'results',
            'elementSetName': 'full',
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
        data=f'<GetRecords xmlns="{OUTPUT_SCHEMA_CSW}" outputSchema="{OUTPUT_SCHEMA_CSW}" resultType="results"><Query><ElementSetName>full</ElementSetName></Query></GetRecords>',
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
            'resultType': 'results',
            'elementSetName': 'full',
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
            'elementSetName': 'full',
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
            'elementSetName': 'full',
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
            'resultType': 'results',
            'elementSetName': 'full',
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


@u.fixture(scope='module')
def root_with_many_records():
    cfg = """
        permissions.all "allow all"

        actions [
            { type "ows" }
        ]

        owsServices+ {
            type "csw"
            uid "CSW_1"
            maxFeatureCount 11
        }
    """
    for n in range(1, 13):
        cfg += f"""
            projects+ {{
                uid "PROJECT_{n}"
                title "PROJECT_{n}"
                metadata.catalogUid "project_{n}"
            }}
        """

    yield u.gws_root(cfg)


def _search_results(res):
    assert gws.lib.xmlx.validator.validate(res.get_data())
    el = gws.lib.xmlx.from_string(res.get_data(), gws.XmlOptions(removeNamespaces=True)).find('SearchResults')
    uids = [r.textof('identifier') for r in el.findall('SummaryRecord')]
    assert int(el.get('numberOfRecordsReturned')) == len(uids)
    assert int(el.get('numberOfRecordsMatched')) == 12
    return uids, int(el.get('nextRecord'))


def _get_records(root, **query):
    return u.http.get(root, '/_/owsService', query_string={'request': 'GetRecords', 'serviceUid': 'CSW_1', **query})


def _uids(start, end):
    return [f'project_{n}' for n in range(start, end + 1)]


def test_GetRecords_hits(root_with_many_records: gws.Root):
    root = root_with_many_records
    assert _search_results(_get_records(root)) == ([], 1)
    assert _search_results(_get_records(root, resultType='hits')) == ([], 1)
    assert _search_results(_get_records(root, resultType='hits', startPosition=5)) == ([], 5)
    assert _search_results(_get_records(root, resultType='hits', startPosition=13)) == ([], 0)


def test_GetRecords_paging(root_with_many_records: gws.Root):
    root = root_with_many_records
    assert _search_results(_get_records(root, resultType='results')) == (_uids(1, 10), 11)
    assert _search_results(_get_records(root, resultType='results', startPosition=11)) == (_uids(11, 12), 0)
    assert _search_results(_get_records(root, resultType='results', maxRecords=5)) == (_uids(1, 5), 6)
    assert _search_results(_get_records(root, resultType='results', startPosition=6, maxRecords=5)) == (_uids(6, 10), 11)
    assert _search_results(_get_records(root, resultType='results', startPosition=8, maxRecords=5)) == (_uids(8, 12), 0)
    assert _search_results(_get_records(root, resultType='results', startPosition=13)) == ([], 0)
    assert _search_results(_get_records(root, resultType='results', maxRecords=0)) == ([], 1)


def test_GetRecords_max_feature_count(root_with_many_records: gws.Root):
    assert _search_results(_get_records(root_with_many_records, resultType='results', maxRecords=100)) == (_uids(1, 11), 12)


def test_GetRecords_paging_post(root_with_many_records: gws.Root):
    s = u.http.post(
        root_with_many_records,
        '/_/owsService/serviceUid/CSW_1',
        data=f'<GetRecords xmlns="{OUTPUT_SCHEMA_CSW}" resultType="results" startPosition="3" maxRecords="2"/>',
        content_type='application/xml',
    )
    assert _search_results(s) == (_uids(3, 4), 5)


def test_GetRecords_paging_invalid(root_with_many_records: gws.Root):
    for query in [
        {'resultType': 'type_1'},
        {'startPosition': 0},
        {'startPosition': 'x'},
        {'maxRecords': -1},
        {'maxRecords': 'x'},
    ]:
        s = _get_records(root_with_many_records, **query)
        assert s.status_code == 400
        assert 'InvalidParameterValue' in s.text


@u.fixture(scope='module')
def root_with_full_record():
    cfg = """
        permissions.all "allow all"

        actions [
            { type "ows" }
        ]

        owsServices+ {
            type "csw"
            uid "CSW_1"
            maxFeatureCount 10000
        }

        projects+ {
            uid "PROJECT_1"
            title "PROJECT_1"
            metadata {METADATA}
        }
    """
    root = u.gws_root(cfg, METADATA={
        **u.metadata.DEFAULT,
        'catalogUid': 'project_1',
        'abstract': 'ABSTRACT',
        'isoSpatialRepresentationType': 'vector',
        'isoScope': 'dataset',
        'contactRole': 'pointOfContact',
    })
    root.get('CSW_1').mdMap['project_1'].wgsExtent = [7, 51, 8, 52]
    yield root


def _get_record(root, output_schema, element_set, request='GetRecords'):
    q = {'request': request, 'serviceUid': 'CSW_1', 'outputSchema': output_schema}
    if request == 'GetRecords':
        q['resultType'] = 'results'
    else:
        q['id'] = 'project_1'
    if element_set:
        q['elementSetName'] = element_set
    s = u.http.get(root, '/_/owsService', query_string=q)
    assert gws.lib.xmlx.validator.validate(s.get_data())
    el = gws.lib.xmlx.from_string(s.get_data(), gws.XmlOptions(removeNamespaces=True))
    if request == 'GetRecords':
        el = el.find('SearchResults')
        assert el.get('elementSet') == (element_set or 'summary')
    assert len(el.children()) == 1
    return el.children()[0]


def _names(el):
    ls = []
    for c in el.children():
        if c.name not in ls:
            ls.append(c.name)
    return ls


def test_element_set_dcmi(root_with_full_record: gws.Root):
    root = root_with_full_record
    brief = ['identifier', 'title', 'type', 'BoundingBox']
    summary = ['identifier', 'title', 'type', 'subject', 'modified', 'abstract', 'BoundingBox']

    for request in ['GetRecords', 'GetRecordById']:
        el = _get_record(root, OUTPUT_SCHEMA_CSW, 'brief', request)
        assert el.name == 'BriefRecord'
        assert _names(el) == brief

        for element_set in ['summary', '']:
            el = _get_record(root, OUTPUT_SCHEMA_CSW, element_set, request)
            assert el.name == 'SummaryRecord'
            assert _names(el) == summary

        el = _get_record(root, OUTPUT_SCHEMA_CSW, 'full', request)
        assert el.name == 'Record'
        assert set(_names(el)) > set(summary)


def test_element_set_iso(root_with_full_record: gws.Root):
    root = root_with_full_record
    ident = 'identificationInfo/MD_DataIdentification'

    for request in ['GetRecords', 'GetRecordById']:
        brief = _get_record(root, OUTPUT_SCHEMA_GMD, 'brief', request)
        assert _names(brief) == ['fileIdentifier', 'hierarchyLevel', 'contact', 'dateStamp', 'identificationInfo']
        assert _names(brief.find(ident)) == ['citation', 'abstract', 'language', 'extent']

        for element_set in ['summary', '']:
            summary = _get_record(root, OUTPUT_SCHEMA_GMD, element_set, request)
            assert set(_names(summary)) > set(_names(brief))
            assert set(_names(summary.find(ident))) > set(_names(brief.find(ident)))
            assert summary.find(f'{ident}/descriptiveKeywords') is None
            assert summary.find('distributionInfo') is not None

        full = _get_record(root, OUTPUT_SCHEMA_GMD, 'full', request)
        assert set(_names(full.find(ident))) > set(_names(summary.find(ident)))
        assert full.find(f'{ident}/descriptiveKeywords') is not None


def test_element_set_post(root_with_full_record: gws.Root):
    for data in [
        f'<GetRecords xmlns="{OUTPUT_SCHEMA_CSW}" resultType="results"><Query><ElementSetName>brief</ElementSetName></Query></GetRecords>',
        f'<GetRecordById xmlns="{OUTPUT_SCHEMA_CSW}"><Id>project_1</Id><ElementSetName>brief</ElementSetName></GetRecordById>',
    ]:
        s = u.http.post(root_with_full_record, '/_/owsService/serviceUid/CSW_1', data=data, content_type='application/xml')
        assert gws.lib.xmlx.validator.validate(s.get_data())
        assert '<csw:BriefRecord>' in s.text


def test_element_set_invalid(root_with_full_record: gws.Root):
    s = _get_records(root_with_full_record, elementSetName='set_1')
    assert s.status_code == 400
    assert 'InvalidParameterValue' in s.text
