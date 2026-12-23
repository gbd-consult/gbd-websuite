"""CSW record builder for the Dublin Core output schema (``csw:Record``)."""

import gws
import gws.base.ows.server as server
import gws.base.ows.server.templatelib as tpl
from gws.lib.xmlx import tag


def record(ta: server.TemplateArgs, md: gws.Metadata):
    """Create a Dublin Core record for a metadata object.

    Args:
        ta: Template arguments.
        md: Metadata of the catalog record.

    Returns:
        A ``csw:BriefRecord``, ``csw:SummaryRecord`` or ``csw:Record`` element,
        depending on the requested element set.
    """

    if ta.cswElementSet == server.CswElementSet.brief:
        return tag('CSW:BriefRecord', _brief_content(md))
    if ta.cswElementSet == server.CswElementSet.summary:
        return tag('CSW:SummaryRecord', _summary_content(md))
    return tag('CSW:Record', _full_content(ta, md))


# NB the schema prescribes the order of elements in brief and summary records


def _brief_content(md: gws.Metadata):
    yield _identification(md)
    yield _bounding_box(md)


def _summary_content(md: gws.Metadata):
    yield _identification(md)
    yield _subjects(md)

    updated = tpl.iso_date(md.dateUpdated)
    if updated:
        yield tag('DCT:modified', updated)
    if md.abstract:
        yield tag('DCT:abstract', md.abstract)

    yield _bounding_box(md)


def _full_content(ta: server.TemplateArgs, md: gws.Metadata):
    yield _identification(md)
    yield _subjects(md)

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

    yield _bounding_box(md)


def _identification(md: gws.Metadata):
    yield tag('DC:identifier', md.catalogUid)
    yield tag('DC:title', md.title)
    if md.isoScope:
        yield tag('DC:type', md.isoScope)


def _subjects(md: gws.Metadata):
    if md.inspireThemeNameEn:
        yield tag('DC:subject', md.inspireThemeNameEn)
    for kw in md.keywords or []:
        yield tag('DC:subject', kw)
    for cat in md.isoTopicCategories or []:
        yield tag('DC:subject', cat)


def _bounding_box(md: gws.Metadata):
    if md.wgsExtent:
        x0, y0, x1, y1 = md.wgsExtent
        yield tag(
            'OWS_0:BoundingBox',
            {'crs': 'urn:ogc:def:crs:EPSG::4326', 'dimensions': 2},
            tag('OWS_0:LowerCorner', f'{tpl.coord_dms(y0)} {tpl.coord_dms(x0)}'),
            tag('OWS_0:UpperCorner', f'{tpl.coord_dms(y1)} {tpl.coord_dms(x1)}'),
        )
