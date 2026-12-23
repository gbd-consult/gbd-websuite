"""CSW GetRecordByIdResponse template."""

import gws.base.ows.server as server
import gws.base.ows.server.templatelib as tpl
import gws.plugin.ows_server.csw.templates.record_dcmi as record_dcmi
import gws.plugin.ows_server.csw.templates.record_iso as record_iso
from gws.lib.xmlx import tag


def main(ta: server.TemplateArgs):
    mdc = ta.metadataCollection
    record = record_dcmi.record if ta.cswOutputProfile == server.CswProfile.DCMI else record_iso.record

    return tpl.to_xml_response(
        ta,
        tag(
            'CSW:GetRecordByIdResponse',
            [record(ta, md) for md in mdc.members]
        ),
    )
