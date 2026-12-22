"""Legend of the ``postgresimage`` layer."""

from typing import cast

import gws
import gws.base.legend

from . import imagelayer

_DEFAULT_KEY_WIDTH = 25
_DEFAULT_KEY_HEIGHT = 25


@gws.ext.config.legend('postgresimage')
class Config(gws.base.legend.Config):
    """Legend of a ``postgresimage`` layer, drawn by MapServer from the SLD rules.

    ``options`` can set the size of the legend keys in pixels, ``keyWidth`` and ``keyHeight``, default 25.
    """

    pass


@gws.ext.object.legend('postgresimage')
class Object(gws.base.legend.Object):
    """Legend of a ``postgresimage`` layer.

    Shows one entry per SLD rule, labelled with the rule name.
    """

    keySize: gws.Size
    """Size of the legend keys in pixels."""

    def configure(self):
        self.keySize = (
            int(self.options.get('keyWidth', _DEFAULT_KEY_WIDTH)),
            int(self.options.get('keyHeight', _DEFAULT_KEY_HEIGHT)),
        )

    def render(self, args=None):
        layer = cast(imagelayer.Object, self.find_closest(gws.ext.object.layer))
        img = layer.mapserver_map().draw_legend(self.keySize)
        return gws.LegendRenderOutput(image=img, size=img.size())
