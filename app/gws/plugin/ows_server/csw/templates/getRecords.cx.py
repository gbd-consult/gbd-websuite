"""CSW GetRecords template."""

import gws
import gws.base.ows.server as server
import gws.base.ows.server.templatelib as tpl
import gws.lib.datetimex
import gws.lib.xmlx
import gws.plugin.ows_server.csw.templates.record_dcmi as record_dcmi
import gws.plugin.ows_server.csw.templates.record_iso as record_iso
from gws.lib.xmlx import tag


def main(ta: server.TemplateArgs):
    return tpl.to_xml_response(
        ta,
        tag('CSW:GetRecordsResponse', {'version': ta.version}, doc(ta)),
    )


def doc(ta: server.TemplateArgs):
    mdc = ta.metadataCollection
    if ta.cswOutputProfile == server.CswProfile.DCMI:
        record = record_dcmi.record
        schema = gws.lib.xmlx.namespace.c.CSW.uri
    else:
        record = record_iso.record
        schema = gws.lib.xmlx.namespace.c.GMD.uri

    yield tag('CSW:SearchStatus', {'timestamp': mdc.timestamp})
    yield tag(
        'CSW:SearchResults',
        {
            'elementSet': ta.cswElementSet,
            'nextRecord': mdc.nextRecord,
            'numberOfRecordsMatched': mdc.numMatched,
            'numberOfRecordsReturned': mdc.numReturned,
            'recordSchema': schema,
        },
        [record(ta, md) for md in mdc.members],
    )
