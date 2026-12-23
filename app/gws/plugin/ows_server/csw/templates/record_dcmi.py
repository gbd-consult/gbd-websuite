"""CSW record builder for the Dublin Core output schema (``csw:Record``)."""

import gws
import gws.base.ows.server as server
import gws.base.ows.server.templatelib as tpl
from gws.lib.xmlx import tag


def record(ta: server.TemplateArgs, md: gws.Metadata):
    """Create a ``csw:Record`` element for a metadata object.

    Args:
        ta: Template arguments.
        md: Metadata of the catalog record.

    Returns:
        The XML element.
    """

    def content():
        yield tag('DC:identifier', md.catalogUid)
        yield tag('DC:title', md.title)

        if md.isoScope:
            yield tag('DC:type', md.isoScope)

        if md.inspireThemeNameEn:
            yield tag('DC:subject', md.inspireThemeNameEn)
        for kw in md.keywords or []:
            yield tag('DC:subject', kw)
        for cat in md.isoTopicCategories or []:
            yield tag('DC:subject', cat)

        if md.abstract:
            yield tag('DCT:abstract', md.abstract)
        if md.contactOrganization:
            yield tag('DC:publisher', md.contactOrganization)
        if md.language3:
            yield tag('DC:language', md.language3)

        created = tpl.iso_date(md.dateCreated)
        if created:
            yield tag('DCT:created', created)
        updated = tpl.iso_date(md.dateUpdated)
        if updated:
            yield tag('DCT:modified', updated)

        if md.accessConstraints:
            yield tag('DC:rights', md.accessConstraints)
        if md.license:
            yield tag('DC:rights', md.license)

        for link in md.metaLinks or []:
            yield tag('DCT:references', ta.url_for(link.url))

        if md.wgsExtent:
            x0, y0, x1, y1 = md.wgsExtent
            yield tag(
                'OWS_0:BoundingBox',
                {'crs': 'urn:ogc:def:crs:EPSG::4326', 'dimensions': 2},
                tag('OWS_0:LowerCorner', f'{tpl.coord_dms(y0)} {tpl.coord_dms(x0)}'),
                tag('OWS_0:UpperCorner', f'{tpl.coord_dms(y1)} {tpl.coord_dms(x1)}'),
            )

    return tag('CSW:Record', content())
