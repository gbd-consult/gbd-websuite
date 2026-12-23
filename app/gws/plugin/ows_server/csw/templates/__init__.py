"""Default templates of the CSW service.

The templates are ``py`` templates. Each template module defines a ``main``
function that takes the template arguments (``gws.base.ows.server.TemplateArgs``)
and returns the response.

Modules:

- ``getCapabilities.cx.py``: the capabilities document (``ows.GetCapabilities``).
- ``describeRecord.cx.py``: the record schema description (``ows.DescribeRecord``).
- ``getRecords.cx.py``: the search results (``ows.GetRecords``).
- ``getRecordById.cx.py``: a single record (``ows.GetRecordById``).
- ``record_dcmi``: helper that builds a ``csw:Record`` (Dublin Core) from a
  ``gws.Metadata`` object; used by the record templates.
- ``record_iso``: helper that builds a ``gmd:MD_Metadata`` record from a
  ``gws.Metadata`` object; used by the record templates.
"""
