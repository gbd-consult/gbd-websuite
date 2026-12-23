"""CSW DescribeRecord template."""

import gws.base.ows.server as server
import gws.base.ows.server.templatelib as tpl
import gws.lib.xmlx
from gws.lib.xmlx import tag


def main(ta: server.TemplateArgs):
    return tpl.to_xml_response(
        ta,
        tag('CSW:DescribeRecordResponse', doc()),
    )


def doc():
    yield schema_component(
        gws.lib.xmlx.namespace.c.CSW.uri,
        'http://schemas.opengis.net/csw/2.0.2/record.xsd',
    )
    yield schema_component(
        gws.lib.xmlx.namespace.c.GMD.uri,
        gws.lib.xmlx.namespace.c.GMD.schemaLocation,
    )


def schema_component(uri, location):
    return tag(
        'CSW:SchemaComponent',
        {'targetNamespace': uri, 'schemaLanguage': 'http://www.w3.org/XML/Schema'},
        tag(
            'XSD:schema',
            {'targetNamespace': uri},
            tag('XSD:include', {'schemaLocation': location}),
        ),
    )
