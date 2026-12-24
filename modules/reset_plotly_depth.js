// Plotly reuses a WebGL canvas for static 3D panels. Its transparency pass
// can leave depth writes disabled, which also prevents the next depth clear.
for (const Context of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
    if (!Context) continue;
    const clear = Context.prototype.clear;
    Context.prototype.clear = function (mask) {
        if (!(mask & this.DEPTH_BUFFER_BIT) || this.getParameter(this.DEPTH_WRITEMASK)) {
            return clear.call(this, mask);
        }
        this.depthMask(true);
        try {
            clear.call(this, mask);
        } finally {
            this.depthMask(false);
        }
    };
}
